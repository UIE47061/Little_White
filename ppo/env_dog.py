import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
import os


class LittleWhiteEnv(gym.Env):
    """四足機器人 MuJoCo 環境，用於 PPO 訓練"""
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}
    
    def __init__(self, render_mode=None):
        super().__init__()
        
        # 載入 MuJoCo 模型
        xml_path = os.path.join(os.path.dirname(__file__), '../simple_little_white/mjcf/scene.xml')
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        
        # 渲染設定
        self.render_mode = render_mode
        self.viewer = None
        
        # 動作空間：12 個關節（4 條腿 x 3 個關節）
        # FL, FR, BL, BR 每條腿: hip, thigh, shin
        self.action_space = spaces.Box(
            low=np.array([-1.5, -3.14, 0.8, -1.5, -3.14, 0.8, 
                         -1.5, -3.14, 0.8, -1.5, -3.14, 0.8]),
            high=np.array([1.5, 3.14, 2.75, 1.5, 3.14, 2.75, 
                          1.5, 3.14, 2.75, 1.5, 3.14, 2.75]),
            dtype=np.float32
        )
        
        # 觀察空間：位置、速度、方向等
        # qpos: 7 (base: 3 pos + 4 quat) + 12 (joints)
        # qvel: 6 (base) + 12 (joints)
        # 總共: 19 + 18 = 37
        obs_dim = 37
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        # 目標：向前移動
        self.target_velocity = 0.5  # m/s
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # 重置模擬狀態
        mujoco.mj_resetData(self.model, self.data)
        
        # 設定初始高度
        self.data.qpos[2] = 0.3  # z 高度
        
        # 初始化關節角度（站立姿勢）
        # hip = 0, thigh = 0.8, shin = 1.6
        for i in range(4):  # 4 條腿
            self.data.qpos[7 + i*3 + 0] = 0.0   # hip
            self.data.qpos[7 + i*3 + 1] = 0.8   # thigh
            self.data.qpos[7 + i*3 + 2] = 1.6   # shin
            
        # 前向模擬幾步讓機器人穩定
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)
            
        observation = self._get_obs()
        info = self._get_info()
        
        return observation, info
    
    def _get_obs(self):
        """獲取觀察值"""
        # Base 位置和方向 (7) + 關節位置 (12)
        qpos = self.data.qpos.copy()[:19]
        
        # Base 速度 (6) + 關節速度 (12)
        qvel = self.data.qvel.copy()[:18]
        
        # 合併觀察
        obs = np.concatenate([qpos, qvel]).astype(np.float32)
        return obs
    
    def _get_info(self):
        """獲取額外資訊"""
        return {
            'x_position': float(self.data.qpos[0]),
            'y_position': float(self.data.qpos[1]),
            'z_position': float(self.data.qpos[2]),
            'x_velocity': float(self.data.qvel[0]),
        }
    
    def step(self, action):
        """執行一步動作"""
        # 設定控制輸入
        self.data.ctrl[:] = action
        
        # 執行模擬步驟
        mujoco.mj_step(self.model, self.data)
        
        # 計算獎勵
        reward = self._compute_reward()
        
        # 檢查是否結束
        terminated = self._is_terminated()
        truncated = False
        
        observation = self._get_obs()
        info = self._get_info()
        
        if self.render_mode == "human":
            self.render()
            
        return observation, reward, terminated, truncated, info
    
    def _compute_reward(self):
        """計算獎勵函數"""
        # 前進速度獎勵
        forward_velocity = self.data.qvel[0]
        forward_reward = forward_velocity
        
        # 保持高度獎勵（避免摔倒）
        height = self.data.qpos[2]
        height_reward = -abs(height - 0.25) * 5.0
        
        # 保持直立獎勵（避免翻倒）
        quat = self.data.qpos[3:7]
        up_reward = quat[3] * 2.0  # w component should be close to 1
        
        # 能量懲罰（避免過度用力）
        energy_penalty = -np.sum(np.square(self.data.ctrl)) * 0.001
        
        # 橫向移動懲罰（保持直線）
        lateral_penalty = -abs(self.data.qvel[1]) * 2.0
        
        # 總獎勵
        total_reward = (
            forward_reward * 5.0 +
            height_reward +
            up_reward +
            energy_penalty +
            lateral_penalty
        )
        
        return total_reward
    
    def _is_terminated(self):
        """檢查是否結束（摔倒）"""
        height = self.data.qpos[2]
        
        # 如果高度太低，視為摔倒
        if height < 0.15:
            return True
            
        # 如果高度太高，視為不穩定
        if height > 0.6:
            return True
            
        return False
    
    def render(self):
        """渲染環境"""
        if self.render_mode == "rgb_array":
            # TODO: 實現 RGB 圖像渲染
            pass
        elif self.render_mode == "human":
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(
                    self.model, self.data
                )
            self.viewer.sync()
    
    def close(self):
        """關閉環境"""
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
