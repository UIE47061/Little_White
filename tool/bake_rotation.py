import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R
import xml.etree.ElementTree as ET

def array_to_string(arr):
    return " ".join([f"{x:.6g}" for x in arr])

def string_to_array(s):
    if s is None: return np.zeros(3)
    return np.array([float(x) for x in s.split()])

def bake_rotation():
    input_path = "mjcf/robot_converted.xml"
    output_path = "mjcf/robot_fixed_upright.xml"
    
    print(f"正在讀取 {input_path} ...")
    tree = ET.parse(input_path)
    root = tree.getroot()
    
    worldbody = root.find("worldbody")
    base_link = None
    for body in worldbody.findall("body"):
        if body.get("name") == "base_link":
            base_link = body
            break
            
    if base_link is None:
        print("錯誤：找不到 base_link")
        return

    # 1. 取得目前的旋轉 (假設你是用 euler="1.57 0 0" 讓他站起來的)
    # 如果你的 base_link 沒有 euler，請手動指定這裡的 degrees
    # 這裡假設我們要繞 X 軸轉 90 度來修正側躺
    rotation_needed = R.from_euler('x', -90, degrees=True) 
    
    # 2. 修正 Base Link 的屬性 (把旋轉拿掉，讓它變成標準 Z-up)
    if 'euler' in base_link.attrib:
        print(f"移除原始旋轉: {base_link.get('euler')}")
        del base_link.attrib['euler']
    if 'quat' in base_link.attrib:
        del base_link.attrib['quat']

    print("正在計算幾何體與關節的新位置...")

    # 3. 修正 Base Link 內部的 Geoms (碰撞箱/外觀)
    for geom in base_link.findall("geom"):
        # 修正位置
        pos = string_to_array(geom.get("pos"))
        new_pos = rotation_needed.apply(pos)
        geom.set("pos", array_to_string(new_pos))
        
        # 修正旋轉
        # 這裡要疊加旋轉 (原本的姿態 * 修正旋轉)
        # MuJoCo 的 quat 是 [w, x, y, z]，但 scipy 是 [x, y, z, w]
        current_quat = string_to_array(geom.get("quat")) if geom.get("quat") else np.array([1, 0, 0, 0])
        r_current = R.from_quat([current_quat[1], current_quat[2], current_quat[3], current_quat[0]])
        
        # 新的旋轉 = 修正旋轉 * 舊旋轉
        r_new = rotation_needed * r_current
        new_q = r_new.as_quat() # x, y, z, w
        geom.set("quat", array_to_string([new_q[3], new_q[0], new_q[1], new_q[2]]))

    # 4. 修正 Base Link 的 Inertial (慣性)
    inertial = base_link.find("inertial")
    if inertial:
        pos = string_to_array(inertial.get("pos"))
        new_pos = rotation_needed.apply(pos)
        inertial.set("pos", array_to_string(new_pos))
        # 慣性矩陣旋轉比較複雜，對於 90 度旋轉，簡單交換數值通常夠用
        # 但嚴謹來說應該用旋轉矩陣轉換張量。這裡做簡化處理：
        # 繞 X 轉 90 度 -> Y 變 Z, Z 變 Y
        if inertial.get("diaginertia"):
            diag = string_to_array(inertial.get("diaginertia"))
            inertial.set("diaginertia", array_to_string([diag[0], diag[2], diag[1]]))

    # 5. 【關鍵】修正四隻腳 (Children Bodies) 的位置
    # 這就是為什麼你自己轉 STL 會失敗，因為你沒轉這裡
    for child in base_link.findall("body"):
        name = child.get("name")
        print(f"正在修正腳: {name}")
        
        # 修正連接點位置 (pos)
        pos = string_to_array(child.get("pos"))
        new_pos = rotation_needed.apply(pos)
        child.set("pos", array_to_string(new_pos))
        
        # 修正連接點角度 (quat)
        current_quat = string_to_array(child.get("quat")) if child.get("quat") else np.array([1, 0, 0, 0])
        r_current = R.from_quat([current_quat[1], current_quat[2], current_quat[3], current_quat[0]])
        r_new = rotation_needed * r_current
        new_q = r_new.as_quat()
        child.set("quat", array_to_string([new_q[3], new_q[0], new_q[1], new_q[2]]))

        # 也要修正 Joint 的軸向 (axis)
        for joint in child.findall("joint"):
            axis = string_to_array(joint.get("axis"))
            new_axis = rotation_needed.apply(axis)
            joint.set("axis", array_to_string(new_axis))

    tree.write(output_path)
    print(f"✅ 成功！新檔案已儲存為: {output_path}")
    print("這個檔案的 Base Link 是標準 Z 朝上，且所有腳的位置都已自動修正。")

if __name__ == "__main__":
    try:
        bake_rotation()
    except ImportError:
        print("需要安裝 scipy: pip install scipy")