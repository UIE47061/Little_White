"""
使用 PPO 訓練四足機器人
"""
import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from env_dog import LittleWhiteEnv


def main():
    # 創建保存目錄
    log_dir = "./logs/"
    models_dir = "./models/ppo/"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    
    # 創建向量化環境（可並行訓練多個環境）
    env = make_vec_env(LittleWhiteEnv, n_envs=4)
    
    # 創建評估環境
    eval_env = LittleWhiteEnv()
    
    # 設定回調函數
    # 每 10000 步保存一次模型
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=models_dir,
        name_prefix='ppo_little_white'
    )
    
    # 定期評估模型
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=models_dir,
        log_path=log_dir,
        eval_freq=5000,
        deterministic=True,
        render=False
    )
    
    # 創建 PPO 模型
    model = PPO(
        "MlpPolicy",           # 多層感知器策略
        env,
        learning_rate=3e-4,    # 學習率
        n_steps=2048,          # 每次更新收集的步數
        batch_size=64,         # 批次大小
        n_epochs=10,           # 每次更新的訓練輪數
        gamma=0.99,            # 折扣因子
        gae_lambda=0.95,       # GAE 參數
        clip_range=0.2,        # PPO clip 範圍
        ent_coef=0.01,         # 熵係數（鼓勵探索）
        verbose=1,             # 顯示訓練資訊
        tensorboard_log=log_dir
    )
    
    print("開始訓練...")
    print(f"模型保存路徑: {models_dir}")
    print(f"日誌保存路徑: {log_dir}")
    
    # 訓練模型
    total_timesteps = 1_000_000  # 總訓練步數
    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_callback, eval_callback],
        progress_bar=True
    )
    
    # 保存最終模型
    final_model_path = os.path.join(models_dir, "ppo_little_white_final")
    model.save(final_model_path)
    print(f"\n訓練完成！最終模型已保存至: {final_model_path}")
    
    # 關閉環境
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
