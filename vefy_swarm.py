import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import cv2
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# --- 1. 环境定义 (与 env.py 保持一致) ---
MAP_SIZE = 3000
CELL_SIZE = 20
GRID_DIM = MAP_SIZE // CELL_SIZE  # 150
RADIUS = 1500.0
N_DRONES = 3
MAX_STEPS = 3000  # 验证时给多一点步数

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
        
        # 计算有效区域掩码
        y, x = np.ogrid[:GRID_DIM, :GRID_DIM]
        center = GRID_DIM / 2
        # +0.5 对齐网格中心
        dist_from_center = np.sqrt((x - center + 0.5)**2 + (y - center + 0.5)**2)
        self.valid_mask = dist_from_center <= (RADIUS / CELL_SIZE)
        self.total_valid_pixels = np.sum(self.valid_mask)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.grid_map = np.zeros((GRID_DIM, GRID_DIM), dtype=np.uint8)
        self.drones = [{'id': i, 'pos': np.array([0.0, 0.0]), 'free_time': 0.0} for i in range(N_DRONES)]
        self.current_time = 0.0
        self.step_count = 0
        self.total_covered_area = 0
        self.active_drone_idx = 0
        return self._get_obs(), {}

    def _get_obs(self):
        drone = self.drones[self.active_drone_idx]
        norm_pos = np.clip(drone['pos'] / RADIUS, -1.0, 1.0)
        return {"map": self.grid_map[np.newaxis, :, :], "drone_pos": norm_pos.astype(np.float32)}

    def _world_to_grid(self, x, y):
        gx = int((x + RADIUS) / CELL_SIZE)
        gy = int((y + RADIUS) / CELL_SIZE)
        return np.clip(gx, 0, GRID_DIM-1), np.clip(gy, 0, GRID_DIM-1)

    def _get_intersection_with_circle(self, start_pos, target_pos):
        v = target_pos - start_pos
        v_len = np.linalg.norm(v)
        if v_len < 1e-4: return start_pos
        dx, dy = v
        sx, sy = start_pos
        a = dx**2 + dy**2
        b = 2 * (sx * dx + sy * dy)
        c = (sx**2 + sy**2) - RADIUS**2
        delta = b**2 - 4*a*c
        if delta < 0: return target_pos
        t = (-b + np.sqrt(delta)) / (2*a)
        return start_pos + v * t

    def step(self, action):
        self.step_count += 1
        drone = self.drones[self.active_drone_idx]
        start_pos = drone['pos'].copy()
        
        # 动作还原
        raw_target = action * RADIUS
        
        # 几何截断
        dist_target = np.linalg.norm(raw_target)
        if dist_target > RADIUS:
            actual_target = self._get_intersection_with_circle(start_pos, raw_target)
        else:
            actual_target = raw_target

        # 移动更新
        move_dist = np.linalg.norm(actual_target - start_pos)
        travel_time = move_dist / CELL_SIZE
        drone['pos'] = actual_target
        drone['free_time'] += travel_time
        
        # 覆盖更新
        start_gx, start_gy = self._world_to_grid(start_pos[0], start_pos[1])
        end_gx, end_gy = self._world_to_grid(actual_target[0], actual_target[1])
        temp_mask = np.zeros_like(self.grid_map)
        cv2.line(temp_mask, (start_gx, start_gy), (end_gx, end_gy), 1, 1)
        new_cells_mask = (temp_mask == 1) & (self.valid_mask) & (self.grid_map == 0)
        n_new_cells = np.sum(new_cells_mask)
        self.grid_map[new_cells_mask] = 1
        self.total_covered_area += n_new_cells

        # 奖励计算 (验证时只作为参考)
        reward = n_new_cells 

        # 调度
        self.drones.sort(key=lambda d: d['free_time'])
        next_drone = self.drones[0]
        self.active_drone_idx = 0
        self.current_time = next_drone['free_time']

        coverage_ratio = self.total_covered_area / self.total_valid_pixels
        terminated = bool(coverage_ratio >= 1.0) # 追求 100%
        truncated = bool(self.step_count >= MAX_STEPS)
        
        info = {"coverage": coverage_ratio, "time": self.current_time}
        
        if self.render_mode == "human":
            self.render()

        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((600, 600))
            pygame.display.set_caption("Drone Hybrid Coverage (PPO + Greedy)")

        img = np.zeros((GRID_DIM, GRID_DIM, 3), dtype=np.uint8)
        img[:] = [20, 20, 20] # 背景深灰色
        img[self.grid_map == 1] = [200, 200, 200] # 已覆盖亮灰色
        
        center = GRID_DIM // 2
        r_grid = int(RADIUS / CELL_SIZE)
        cv2.circle(img, (center, center), r_grid, (0, 255, 0), 1)
        
        for d in self.drones:
            gx, gy = self._world_to_grid(d['pos'][0], d['pos'][1])
            cv2.circle(img, (gx, gy), 2, (0, 0, 255), -1)

        surf = pygame.surfarray.make_surface(img.transpose(1, 0, 2))
        surf = pygame.transform.scale(surf, (600, 600))
        self.screen.blit(surf, (0, 0))
        
        # 绘制 UI
        font = pygame.font.SysFont("Arial", 24)
        status = "PPO Mode" if (self.total_covered_area/self.total_valid_pixels) < 0.98 else "CLEANUP Mode"
        color = (0, 255, 0) if status == "PPO Mode" else (255, 0, 255)
        
        text = f"Cov: {self.total_covered_area/self.total_valid_pixels:.2%} | Time: {int(self.current_time)} | {status}"
        text_surf = font.render(text, True, color)
        self.screen.blit(text_surf, (10, 10))

        pygame.event.pump()
        pygame.display.update()

    def close(self):
        if self.screen is not None:
            pygame.quit()

# --- 2. 混合策略辅助函数 ---

def get_cleanup_action(env_instance):
    """
    针对未覆盖区域的贪婪策略算法
    """
    # 1. 找出所有还没覆盖的格子坐标 (row, col)
    uncovered_mask = (env_instance.grid_map == 0) & (env_instance.valid_mask)
    uncovered_indices = np.argwhere(uncovered_mask)
    
    if len(uncovered_indices) == 0:
        return np.array([0.0, 0.0]) # 已经全覆盖了

    # 2. 获取当前行动无人机的格子坐标
    drone = env_instance.drones[env_instance.active_drone_idx]
    # world -> grid 公式: idx = (pos + R) / CELL
    d_row = int((drone['pos'][1] + RADIUS) / CELL_SIZE)
    d_col = int((drone['pos'][0] + RADIUS) / CELL_SIZE)
    drone_grid_pos = np.array([d_row, d_col])

    # 3. 找到离当前无人机最近的未覆盖点 (最近邻搜索)
    # 计算距离矩阵
    dists = np.linalg.norm(uncovered_indices - drone_grid_pos, axis=1)
    nearest_idx = np.argmin(dists)
    target_yx = uncovered_indices[nearest_idx] # [row, col]

    # 4. 将目标格子转回世界坐标
    # grid -> world 公式: pos = idx * CELL - R + offset
    target_y = target_yx[0] * CELL_SIZE - RADIUS + (CELL_SIZE/2)
    target_x = target_yx[1] * CELL_SIZE - RADIUS + (CELL_SIZE/2)
    
    target_pos = np.array([target_x, target_y])
    
    # 5. 构造 Action
    # 因为 step 中 actual = action * RADIUS
    # 所以 action = target_pos / RADIUS
    action = target_pos / RADIUS
    
    # 确保在 [-1, 1] 范围内
    return np.clip(action, -1.0, 1.0)

# --- 3. 主验证程序 ---

if __name__ == "__main__":
    # 路径配置
    model_path = "models/PPO_Final/ppo_model"
    stats_path = "models/PPO_Final/vec_normalize.pkl"

    if not os.path.exists(stats_path):
        print(f"❌ 错误: 找不到 {stats_path}，请先运行训练脚本。")
        exit()

    print("🚀 初始化验证环境...")
    eval_env = DummyVecEnv([lambda: DroneCoverageEnv(render_mode="human")])
    
    # 加载归一化统计量 (重要!)
    eval_env = VecNormalize.load(stats_path, eval_env)
    eval_env.training = False     # 测试模式：停止更新均值方差
    eval_env.norm_reward = False  # 测试模式：观察原始奖励

    # 加载模型
    model = PPO.load(model_path, env=eval_env)
    
    # 阈值设定：超过 98% 后切换策略
    THRESHOLD_CLEANUP = 0.98

    print("🎥 开始演示 (PPO -> 98% -> Greedy -> 100%)...")
    obs = eval_env.reset()
    
    try:
        while True:
            # 获取内部真实环境对象 (VecEnv 做了包装，通过 envs[0] 获取)
            real_env = eval_env.envs[0]
            current_cov = real_env.total_covered_area / real_env.total_valid_pixels
            
            # --- 混合策略逻辑 ---
            if current_cov < THRESHOLD_CLEANUP:
                # 阶段 1: PPO 快速探索
                # deterministic=False: 允许一点随机性，避免早期卡死
                action, _ = model.predict(obs, deterministic=False)
                final_action = action
            else:
                # 阶段 2: 贪婪收尾 (Cleanup)
                # 计算指向最近未覆盖点的向量
                cleanup_act = get_cleanup_action(real_env)
                # 包装成 VecEnv 需要的 shape (batch_size, action_dim)
                final_action = np.array([cleanup_act])
                
                # 打印剩余像素数
                left_pixels = real_env.total_valid_pixels - real_env.total_covered_area
                print(f"\r🧹 [收尾中] 剩余盲区: {left_pixels} 个像素   ", end="")

            # 执行动作
            obs, reward, done, info = eval_env.step(final_action)
            
            # 状态打印
            if current_cov < THRESHOLD_CLEANUP:
                info_data = info[0]
                print(f"\r🤖 [PPO 模式] Cov: {info_data['coverage']:.2%} | Time: {info_data['time']:.1f}", end="")

            # 检测完成
            if info[0]['coverage'] >= 0.9999: # 实际上就是 1.0
                print("\n\n🎉🎉🎉 任务完成！100% 全覆盖达成！")
                print(f"⏱️ 总耗时: {info[0]['time']:.1f}")
                pygame.time.wait(3000) # 停留 3 秒展示成果
                obs = eval_env.reset()
                print("\n🔄 开始新的一轮...")

            # 稍微加速一点显示
            pygame.time.wait(10)

    except KeyboardInterrupt:
        print("\n演示结束")
        eval_env.close()
