import mujoco
import mujoco.viewer
import time
import numpy as np
import os

def main():
    # 設定場景路徑
    scene_path = 'simple_little_white/mjcf/scene.xml'
    
    # 檢查檔案是否存在
    if not os.path.exists(scene_path):
        print(f"錯誤: 找不到 {scene_path}")
        print("請確認你已經建立了 mjcf/scene.xml 並且 robot_converted.xml 也在 mjcf 資料夾內。")
        return

    print(f"正在載入: {scene_path}")
    
    try:
        # 載入模型
        model = mujoco.MjModel.from_xml_path(scene_path)
        data = mujoco.MjData(model)
    except Exception as e:
        print(f"載入失敗: {e}")
        return

    data.qpos[0] = 5
    
    # 開啟 Viewer
    with mujoco.viewer.launch_passive(model, data) as viewer:
        print("模擬開始！按下 Space 鍵可以暫停/繼續")
        
        # 初始化時間
        start_time = time.time()
        
        while viewer.is_running():
            step_start = time.time()

            # --- 控制區域 ---
            # 這裡可以設定馬達目標
            # 例如：全部馬達歸零 (伸直/放鬆)
            # data.ctrl[:] = 0 
            
            # 如果你想測試站立姿勢 (假設順序是 FL, FR, BL, BR 的 hip, thigh, shin)
            # 你可以取消下面這行的註解來測試：
            # data.ctrl[:] = [0, 0.8, -1.5,  0, 0.8, -1.5,  0, 0.8, -1.5,  0, 0.8, -1.5]

            # ----------------

            # 物理模擬一步
            mujoco.mj_step(model, data)

            # 更新畫面
            viewer.sync()

            # 控制模擬速度 (保持實時)
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

if __name__ == '__main__':
    main()