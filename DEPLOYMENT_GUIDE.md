# 模型封装和发布指南

## 📋 概述

本项目提供了一个完整的解决方案，用于将您的CNN-BiLSTM轴承RUL预测模型封装成一个**保护源代码**的Python包，可以安全地上传到GitHub供他人使用。

## 🔐 代码保护策略

### 1. 核心模型编译为二进制
- 使用Cython将 `core_model.py` 编译为 `.pyd` (Windows) 或 `.so` (Linux/Mac)
- 编译后的二进制文件无法被反编译查看源代码
- 用户只能调用API，无法看到模型实现细节

### 2. 分层架构
```
用户可见层：
├── predictor.py     # 公开API接口
├── utils.py         # 工具函数
└── examples/        # 使用示例

隐藏层（编译后）：
└── model.pyd        # 核心模型实现（二进制）
```

## 🚀 发布步骤

### 步骤 1: 准备您的训练好的模型

1. 将您原始代码中的训练好的模型权重保存下来：

```python
# 在您的原始训练代码中添加
torch.save({
    'model_state_dict': model.state_dict(),
    'mean': train_dataset.mean,  # 保存归一化参数
    'std': train_dataset.std
}, 'pretrained/cnn_bilstm_phm2012.pth')
```

2. 将保存的 `.pth` 文件复制到 `pretrained/` 目录

### 步骤 2: 安装编译依赖

```bash
pip install cython numpy torch
```

### 步骤 3: 编译模型

运行编译脚本：

```bash
python compile_model.py
```

这将：
- 将 `core_model.py` 编译为二进制模块 `model.pyd`
- 删除原始 `.py` 源文件
- 创建 `dist_package/` 发布目录

### 步骤 4: 测试编译后的包

```bash
cd dist_package
python examples/demo_prediction.py
```

确保模型能正常运行。

### 步骤 5: 上传到GitHub

1. 创建新的GitHub仓库
2. 上传 `dist_package/` 目录的内容（不包含源代码）
3. 用户将看到的文件结构：

```
your-repo/
├── bearing_rul/
│   ├── __init__.py
│   ├── model.pyd         # 二进制，看不到源码
│   ├── predictor.py      # API接口
│   └── utils.py
├── pretrained/
│   └── cnn_bilstm_phm2012.pth
├── examples/
├── README.md
├── requirements.txt
└── setup.py
```

## 🎯 用户使用方式

用户克隆您的仓库后，可以直接使用：

```python
from bearing_rul import BearingRULPredictor

# 初始化预测器
predictor = BearingRULPredictor()

# 准备数据（10个时间步，每步2560个采样点）
data = load_your_data()  # shape: (10, 2560)

# 预测RUL
rul = predictor.predict(data)
print(f"预测的RUL: {rul}")
```

## 🛡️ 安全性说明

### 保护的内容
✅ CNN网络架构细节
✅ BiLSTM层配置
✅ 特征提取方法
✅ 前向传播实现
✅ 模型内部参数

### 公开的内容
- 预测接口API
- 数据预处理方法
- 评估指标计算
- 使用示例

## 📝 自定义配置

### 修改模型参数

如果您的模型参数不同，修改 `core_model.py` 中的默认值：

```python
def __init__(self, input_size=2560,  # 修改为您的信号长度
            sequence_length=10,       # 修改为您的序列长度
            cnn_channels=32,          # 修改为您的CNN通道数
            lstm_hidden=64):          # 修改为您的LSTM隐藏层大小
```

### 添加更多功能

在 `predictor.py` 中添加新的公开方法：

```python
def your_custom_method(self, data):
    """您的自定义功能"""
    # 实现
    pass
```

## ⚠️ 注意事项

1. **Python版本兼容性**：编译的二进制文件与Python版本相关，建议为Python 3.7-3.10分别编译

2. **平台兼容性**：
   - Windows: `.pyd` 文件
   - Linux/Mac: `.so` 文件
   - 可能需要为不同平台分别编译

3. **依赖管理**：确保 `requirements.txt` 包含所有必要的运行时依赖

4. **模型更新**：如果需要更新模型，重新运行编译流程

## 🔍 验证检查清单

发布前请确认：

- [ ] 模型权重文件（.pth）已包含在 `pretrained/` 目录
- [ ] 编译成功生成 `.pyd` 或 `.so` 文件  
- [ ] 原始 `core_model.py` 已删除
- [ ] 示例代码运行正常
- [ ] README文档完整
- [ ] License文件已添加
- [ ] .gitignore配置正确

## 💡 高级选项

### 选项1: 部分开源
如果想开源部分模型结构，可以：
1. 只编译关键层
2. 公开基础架构
3. 隐藏特殊技巧

### 选项2: 云端API
更安全的方案：
1. 部署模型到云端
2. 提供REST API
3. 客户端只调用API

### 选项3: 加密授权
商业化方案：
1. 添加license验证
2. 硬件绑定
3. 时间限制

## 📞 技术支持

如有问题，可以：
1. 查看 `examples/` 目录的示例
2. 阅读代码注释
3. 提交GitHub Issue
4. 联系作者

## 🎉 完成

恭喜！您的模型已经安全封装，可以放心分享给他人使用，而不用担心核心代码泄露。

祝您的项目顺利！
