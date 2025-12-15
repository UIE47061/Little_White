import mujoco
import os

# 設定輸入和輸出路徑
input_urdf = "urdf/simple_little_white.urdf"
output_xml = "mjcf/robot_converted.xml"

# 確保輸出資料夾存在
os.makedirs("mjcf", exist_ok=True)

print(f"正在讀取: {input_urdf} ...")

try:
    # 1. 載入模型
    model = mujoco.MjModel.from_xml_path(input_urdf)
    
    # 2. 儲存 XML
    # 修正點：函式名稱是 mj_saveLastXML (注意大小寫 L, X, M, L)
    mujoco.mj_saveLastXML(output_xml, model)
    
    print(f"✅ 轉換成功！")
    print(f"檔案已儲存至: {output_xml}")
    print("雖然上面有很多 WARNING，但那是因為 collision 沒有命名，可以忽略。")

except Exception as e:
    print(f"❌ 轉換失敗: {e}")