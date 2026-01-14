import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import cv2
import math
import os
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from numba import njit # 引入 Numba
from tqdm import tqdm # 引入进度条

# --- 1. 全局配置参数 ---
MAP_SIZE = 3000
CELL_SIZE = 20
GRID_DIM = MAP_SIZE // CELL_SIZE  # 150
RADIUS = 1500.0
N_DRONES = 3
MAX_STEPS = 1000

# ==========================================
# 🚀 Numba 加速函数 (静态编译，速度极快)
# ==========================================

@njit(fastmath=True)
def get_intersection_numba(start_pos, target_pos, radius):
    """
    计算线段与圆的交点 (数学运算加速)
    """
    vx = target_pos[0] - start_pos[0]
    vy = target_pos[1] - start_pos[1]
    
    # 手写 norm 避免 numpy 开销
    v_len = math.sqrt(vx**2 + vy**2)
    
    if v_len < 1e-4: 
        return start_pos
        
    dx, dy = vx, vy
    sx, sy = start_pos[0], start_pos[1]
    
    a = dx**2 + dy**2
    b = 2 * (sx * dx + sy * dy)
    c = (sx**2 + sy**2) - radius**2
    
    delta = b**2 - 4*a*c
    
    if delta < 0:
        return target_pos
        
    t = (-b + math.sqrt(delta)) / (2*a)
    
    # 计算交点
    ix = start_pos[0] + vx * t
    iy = start_pos[1] + vy * t
    return np.array([ix, iy], dtype=np.float32)

@njit(fastmath=True)
def update_grid_bresenham(grid_map, valid_mask, x0, y0, x1, y1):
    """
    使用 Bresenham 算法画线并同时统计新覆盖点
    替代了原本的 cv2.line + numpy boolean indexing，这部分是原本最耗时的
    """
    count = 0
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    while True:
        # 边界检查
        if 0 <= x0 < grid_map.shape[1] and 0 <= y0 < grid_map.shape[0]:
            # 逻辑：在圆内(valid) 且 之前是0
            if valid_mask[y0, x0] and grid_map[y0, x0] == 0:
                grid_map[y0, x0] = 1 # 标记为已探索
                count += 1
        
        if x0 == x1 and y0 == y1:
            break
            
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy
            
    return count

# ==========================================
# 📊 自定义进度条回调
# ==========================================
class TQDMProgressCallback(BaseCallback):
    def __init__(self, total_timesteps, verbose=0):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.pbar = None

    def _on_training_start(self):
        # 初始化进度条
        self.pbar = tqdm(total=self.total_timesteps, desc="🚀 Training", unit="steps")

    def _on_step(self) -> bool:
        # 更新进度条
        self.pbar.update(self.training_env.num_envs)
        
        # 获取最新的 info
        infos = self.locals.get("infos", [{}])[0]
        
        # 在进度条后面显示当前状态
        postfix = {}
        if "coverage" in infos:
            postfix["cov"] = f"{infos['coverage']:.1%}"
        if "ep_rew_mean" in self.logger.name_to_value:
             postfix["rew"] = f"{self.logger.name_to_value['ep_rew_mean']:.1f}"
             
        self.pbar.set_postfix(postfix)
        
        # 记录到 Tensorboard
        if "coverage" in infos:
            self.logger.record("custom/coverage", infos['coverage'])
            
        return True

    def _on_training_end(self):
        if self.pbar:
            self.pbar.close()

# ==========================================
# 🎮 环境类 (调用 Numba 函数)
# ==========================================
class DroneCoverageEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, render_mode=None):
        super(DroneCoverageEnv, self).__init__()
        
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "map": spaces.Box(low=0, high=1, shape=(1, GRID_DIM, GRID_DIM), dtype=np.uint8),
            "drone_pos": spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)
        })

        self.render_mode = render_mode
        self.screen = None
        
        # 预计算掩码
        y, x = np.ogrid[:GRID_DIM, :GRID_DIM]
        center = GRID_DIM / 2
        dist_from_center = np.sqrt((x - center + 0.5)**2 + (y - center + 0.5)**2)
        # 转换为布尔值，方便 Numba 处理
        self.valid_mask = (dist_from_center <= (RADIUS / CELL_SIZE)).astype(np.bool_)
        self.total_valid_pixels = np.sum(self.valid_mask)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.grid_map = np.zeros((GRID_DIM, GRID_DIM), dtype=np.uint8)
        self.drones = [{'id': i, 'pos': np.array([0.0, 0.0], dtype=np.float32), 'free_time': 0.0} 
                       for i in range(N_DRONES)]
        self.current_time = 0.0
        self.step_count = 0
        self.total_covered_area = 0
        self.active_drone_idx = 0
        return self._get_obs(), {}

    def _get_obs(self):
        drone = self.drones[self.active_drone_idx]
        norm_pos = np.clip(drone['pos'] / RADIUS, -1.0, 1.0)
        return {
            "map": self.grid_map[np.newaxis, :, :],
            "drone_pos": norm_pos.astype(np.float32)
        }

    def _world_to_grid(self, x, y):
        gx = int((x + RADIUS) / CELL_SIZE)
        gy = int((y + RADIUS) / CELL_SIZE)
        return min(max(gx, 0), GRID_DIM-1), min(max(gy, 0), GRID_DIM-1)

    def step(self, action):
        self.step_count += 1
        drone = self.drones[self.active_drone_idx]
        start_pos = drone['pos'].copy()
        
        raw_target = action * RADIUS
        dist_target = math.sqrt(raw_target[0]**2 + raw_target[1]**2)
        
        # 1. 几何计算 (调用 Numba)
        if dist_target > RADIUS:
            actual_target = get_intersection_numba(start_pos, raw_target, RADIUS)
        else:
            actual_target = raw_target

        move_dist = math.sqrt((actual_target[0]-start_pos[0])**2 + (actual_target[1]-start_pos[1])**2)
        travel_time = move_dist / CELL_SIZE
        
        drone['pos'] = actual_target
        drone['free_time'] += travel_time
        
        start_gx, start_gy = self._world_to_grid(start_pos[0], start_pos[1])
        end_gx, end_gy = self._world_to_grid(actual_target[0], actual_target[1])
        
        # 2. 覆盖更新 (调用 Numba)
        # 这里直接原地修改 self.grid_map 并返回新增数量，无需再创建 temp mask
        n_new_cells = update_grid_bresenham(
            self.grid_map, 
            self.valid_mask, 
            start_gx, start_gy, 
            end_gx, end_gy
        )
        
        self.total_covered_area += n_new_cells

        # 3. 奖励计算
        r_explore = (n_new_cells / 75.0) * 5.0
        r_time = -(travel_time / 150.0) * 0.5
        dist_from_origin = math.sqrt(actual_target[0]**2 + actual_target[1]**2)
        r_dist = (dist_from_origin / RADIUS) * 0.2
        
        reward = r_explore + r_time + r_dist

        # 调度逻辑
        self.drones.sort(key=lambda d: d['free_time'])
        self.active_drone_idx = 0
        self.current_time = self.drones[0]['free_time']

        coverage_ratio = self.total_covered_area / self.total_valid_pixels
        terminated = bool(coverage_ratio > 0.98)
        truncated = bool(self.step_count >= MAX_STEPS)
        
        if terminated:
            reward += 10.0

        info = {"coverage": coverage_ratio, "time": self.current_time}
        if self.render_mode == "human":
            self.render()

        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((600, 600))
            pygame.display.set_caption("Drone PPO")
        
        img = np.zeros((GRID_DIM, GRID_DIM, 3), dtype=np.uint8)
        img[self.grid_map == 1] = [200, 200, 200]
        center = GRID_DIM // 2
        r_grid = int(RADIUS / CELL_SIZE)
        cv2.circle(img, (center, center), r_grid, (0, 255, 0), 1)
        for d in self.drones:
            gx, gy = self._world_to_grid(d['pos'][0], d['pos'][1])
            cv2.circle(img, (gx, gy), 2, (0, 0, 255), -1)
            
        surf = pygame.surfarray.make_surface(img.transpose(1, 0, 2))
        surf = pygame.transform.scale(surf, (600, 600))
        self.screen.blit(surf, (0, 0))
        pygame.event.pump()
        pygame.display.update()

    def close(self):
        if self.screen is not None:
            pygame.quit()

# --- 主程序 ---
if __name__ == "__main__":
    models_dir = "models/PPO_Optimized"
    log_dir = "logs"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # 1. 创建环境 (VecNormalize)
    env = DummyVecEnv([lambda: DroneCoverageEnv(render_mode=None)])
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10., clip_reward=10.)

    model = PPO(
        "MultiInputPolicy", 
        env, 
        verbose=0, # 关闭 PPO 自带的日志，用我们自己的进度条
        tensorboard_log=log_dir,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64
    )

    print("🚀 开始极速训练 (Numba + TQDM)...")
    
    TOTAL_TIMESTEPS = 100000
    # 使用自定义进度条回调
    progress_callback = TQDMProgressCallback(total_timesteps=TOTAL_TIMESTEPS)
    
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=progress_callback)
    
    model.save(f"{models_dir}/ppo_numba")
    env.save(f"{models_dir}/vec_normalize.pkl")
    
    print("\n✅ 训练完成")
    env.close()
