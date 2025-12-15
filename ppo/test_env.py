"""
快速測試環境是否正常運作
"""
from env_dog import LittleWhiteEnv
import numpy as np


def main():
    print("創建環境...")
    env = LittleWhiteEnv()
    
    print("重置環境...")
    obs, info = env.reset()
    print(f"觀察空間維度: {obs.shape}")
    print(f"動作空間維度: {env.action_space.shape}")
    print(f"初始位置: X={info['x_position']:.3f}, Z={info['z_position']:.3f}")
    
    print("\n執行 100 步隨機動作...")
    total_reward = 0
    for step in range(100):
        # 隨機動作
        action = env.action_space.sample()
        
        # 執行一步
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        if step % 20 == 0:
            print(f"步數 {step}: 獎勵={reward:.3f}, X位置={info['x_position']:.3f}, "
                  f"高度={info['z_position']:.3f}")
        
        if terminated or truncated:
            print(f"\n回合在第 {step} 步結束")
            break
    
    print(f"\n總獎勵: {total_reward:.2f}")
    print("環境測試完成！可以開始訓練了。")
    env.close()


if __name__ == "__main__":
    main()
