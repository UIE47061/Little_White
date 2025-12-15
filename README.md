# Little White - 四足機器人模擬與強化學習

這是一個四足機器人（Little White）的 MuJoCo 模擬環境與 PPO 強化學習訓練專案。

## 📁 專案結構

```
Little_White/
├── simple_little_white/        # 機器人描述檔案
│   ├── mjcf/                   # MuJoCo XML 格式
│   │   ├── robot_fixed_upright.xml  # 機器人模型（已修正直立）
│   │   └── scene.xml           # 場景配置
│   ├── urdf/                   # URDF 格式
│   │   └── simple_little_white.urdf
│   ├── meshes/                 # 3D 模型檔案
│   ├── bake_rotation.py        # 旋轉烘焙工具
│   ├── convert_to_mjcf.py      # URDF 轉 MJCF 工具
│   └── mujoco_test.py          # 基本模擬測試
│
├── ppo/                        # PPO 強化學習訓練
│   ├── env_dog.py              # Gymnasium 環境定義
│   ├── train_ppo.py            # PPO 訓練腳本
│   ├── test_ppo.py             # 模型測試腳本
│   ├── test_env.py             # 環境測試腳本
│   ├── requirements.txt        # Python 依賴套件
│   ├── models/                 # 訓練好的模型（自動生成）
│   └── logs/                   # 訓練日誌（自動生成）
│
└── README.md                   # 本檔案
```

## 🤖 機器人規格

- **類型**: 四足機器人
- **腿數**: 4 條（FL, FR, BL, BR）
- **每條腿關節數**: 3 個（hip, thigh, shin）
- **總關節數**: 12 個
- **執行器類型**: 位置控制

### 關節範圍

| 關節 | 範圍 (弧度) | 控制範圍 (弧度) |
|------|------------|----------------|
| Hip (左前/左後) | -1.5 ~ 1.5 | 同關節範圍 |
| Hip (右前/右後) | -1.5 ~ 1.5 | 同關節範圍 |
| Thigh | -3.14 ~ 3.14 | 同關節範圍 |
| Shin | 0.8 ~ 2.75 | 同關節範圍 |

## 🚀 快速開始

### 1. 環境需求

- Python 3.8+
- MuJoCo 3.0+
- macOS / Linux / Windows

### 2. 安裝依賴

#### 基本模擬（僅需 MuJoCo）
```bash
pip install mujoco
```

#### PPO 訓練（完整依賴）
```bash
cd ppo
pip install -r requirements.txt
```

### 3. 基本模擬測試

```bash
# 在專案根目錄
python mujoco_test.py

# 或在 simple_little_white 目錄
cd simple_little_white
mjpython mujoco_test.py
```

這會啟動 MuJoCo viewer，您可以：
- 使用滑鼠拖曳旋轉視角
- 使用右側控制面板調整關節角度
- 按空白鍵暫停/繼續模擬

## 🎯 PPO 強化學習訓練

### 1. 測試環境

先確認環境正常運作：

```bash
cd ppo
python test_env.py
```

### 2. 開始訓練

```bash
python train_ppo.py
```

訓練參數：
- **總訓練步數**: 1,000,000
- **並行環境數**: 4
- **學習率**: 3e-4
- **檢查點保存頻率**: 每 10,000 步
- **評估頻率**: 每 5,000 步

訓練過程中會自動：
- 保存模型檢查點到 `models/ppo/`
- 記錄訓練日誌到 `logs/`
- 定期評估模型性能

### 3. 監控訓練進度

在另一個終端視窗啟動 TensorBoard：

```bash
cd ppo
tensorboard --logdir ./logs
```

然後在瀏覽器開啟 `http://localhost:6006` 查看訓練曲線。

### 4. 測試訓練好的模型

```bash
python test_ppo.py
```

這會載入訓練好的模型並在 MuJoCo viewer 中展示機器人的行走能力。

## 🎮 環境設定

### 觀察空間 (37 維)
- Base 位置和姿態 (7): x, y, z, qw, qx, qy, qz
- 關節位置 (12): 12 個關節角度
- Base 速度 (6): 線速度和角速度
- 關節速度 (12): 12 個關節角速度

### 動作空間 (12 維)
- 每個維度對應一個關節的目標角度（弧度）
- 順序: FL(hip, thigh, shin), FR(...), BL(...), BR(...)

### 獎勵函數
- **前進獎勵**: 鼓勵 X 方向移動
- **高度獎勵**: 保持適當高度（~0.25m）
- **直立獎勵**: 避免翻倒
- **能量懲罰**: 避免過度用力
- **橫向懲罰**: 保持直線行走

## ⚙️ 自訂調整

### 修改獎勵函數

編輯 `ppo/env_dog.py` 中的 `_compute_reward()` 方法來調整訓練目標。

### 調整超參數

編輯 `ppo/train_ppo.py` 中的 PPO 參數：
- `learning_rate`: 學習率
- `n_steps`: 每次更新收集的步數
- `batch_size`: 批次大小
- `ent_coef`: 熵係數（控制探索程度）

### 修改機器人模型

編輯 `simple_little_white/mjcf/robot_fixed_upright.xml` 來調整：
- 關節範圍 (`range` 屬性)
- 執行器力量 (`forcerange` 屬性)
- 質量、慣性等物理參數
