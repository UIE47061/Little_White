"""
測試訓練好的 PPO 模型
"""
import time
from stable_baselines3 import PPO
from env_dog import LittleWhiteEnv


def main():
    # 載入訓練好的模型
    model_path = "./models/ppo/ppo_little_white_final.zip"
    
    try:
        model = PPO.load(model_path)
        print(f"成功載入模型: {model_path}")
    except FileNotFoundError:
        print(f"找不到模型文件: {model_path}")
        print("請先執行 train_ppo.py 訓練模型")
        return
    
    # 創建環境（使用人類渲染模式）
    env = LittleWhiteEnv(render_mode="human")
    
    # 運行多個回合
    num_episodes = 5
    
    for episode in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        step_count = 0
        done = False
        
        print(f"\n開始第 {episode + 1} 回合...")
        
        while not done:
            # 使用模型預測動作
            action, _states = model.predict(obs, deterministic=True)
            
            # 執行動作
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            step_count += 1
            
            # 渲染
            env.render()
            time.sleep(0.01)  # 控制播放速度
            
            # 顯示資訊
            if step_count % 50 == 0:
                print(f"步數: {step_count}, "
                      f"累積獎勵: {episode_reward:.2f}, "
                      f"X位置: {info['x_position']:.3f}, "
                      f"X速度: {info['x_velocity']:.3f}")
        
        print(f"回合 {episode + 1} 結束")
        print(f"總步數: {step_count}")
        print(f"總獎勵: {episode_reward:.2f}")
        print(f"最終X位置: {info['x_position']:.3f}")
    
    env.close()
    print("\n測試完成！")


if __name__ == "__main__":
    main()
