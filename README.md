# 3D Gaussian Splatting Visualization

一个用于学习和理解3D高斯泼溅（3D Gaussian Splatting）技术的Python可视化系统。

## 项目介绍

3D高斯泼溅是一种先进的3D场景表示和渲染技术，它将3D场景表示为一组3D高斯函数。每个高斯由以下参数定义：
- **位置（均值）**: 3D空间中的位置
- **形状（协方差矩阵）**: 由缩放和旋转参数构建
- **颜色**: RGB颜色值
- **不透明度**: 控制透明度

本项目提供了一个交互式可视化系统，帮助用户直观地理解这项技术的基本原理。

### 主要特性

- ✨ **交互式3D可视化**: 使用Matplotlib创建的交互式3D视图
- 🎮 **相机控制**: 支持旋转、缩放和平移操作
- 🎨 **多种几何形状**: 支持球体和立方体的高斯点云生成
- 📸 **截图保存**: 可以保存当前视图为图像文件
- ⚙️ **命令行配置**: 灵活的命令行参数支持
- 🧮 **数学精确性**: 实现了完整的3D高斯函数计算

## 安装说明

### 前置要求

- Python 3.7 或更高版本
- pip 包管理器

### 安装步骤

1. **克隆或下载项目**
   ```bash
   # 如果使用git
   git clone <repository-url>
   cd 3d-gaussian-splatting-visualization
   ```

2. **安装依赖**
   ```bash
   pip install -r requirements.txt
   ```

   主要依赖包括：
   - `numpy`: 数值计算和矩阵运算
   - `matplotlib`: 3D可视化
   - `scipy`: 高斯函数计算（可选）
   - `hypothesis`: 基于属性的测试（仅用于开发）

3. **验证安装**
   ```bash
   python main.py --help
   ```

## 使用示例

### 基本使用

运行默认演示场景：
```bash
python main.py
```

这将创建一个包含多个彩色几何形状的演示场景：
- 左侧红色球体
- 右侧蓝色立方体
- 上方绿色球体
- 下方黄色球体

### 命令行选项

#### 指定点数量
```bash
python main.py --num-points 100
```
创建每个形状包含100个高斯点的场景。

#### 选择几何形状
```bash
# 仅显示球体
python main.py --shape sphere

# 仅显示立方体
python main.py --shape cube

# 显示完整演示场景（默认）
python main.py --shape demo
```

#### 保存截图
```bash
python main.py --output screenshot.png
```
启动时自动保存当前视图到指定文件。

#### 组合使用
```bash
python main.py --shape sphere --num-points 200 --output sphere_200.png
```
创建包含200个点的球体并保存截图。

### 交互控制

在可视化窗口中，您可以使用以下控制：

- **鼠标拖动**: 旋转视图
- **鼠标滚轮**: 缩放视图
- **方向键**: 平移视图
- **'S' 键**: 保存当前视图的截图
- **'R' 键**: 重置视图到初始状态
- **关闭窗口**: 退出程序

## 演示场景说明

### 默认演示场景（`--shape demo`）

默认演示场景展示了3D高斯泼溅的多个方面：

1. **红色球体**（左侧）
   - 位置: (-2.0, 0.0, 0.0)
   - 半径: 0.8
   - 演示球形分布的高斯点

2. **蓝色立方体**（右侧）
   - 位置: (2.0, 0.0, 0.0)
   - 大小: 1.5
   - 演示立方体体积内的随机分布

3. **绿色球体**（上方）
   - 位置: (0.0, 1.5, 0.0)
   - 半径: 0.6
   - 演示不同大小的球体

4. **黄色球体**（下方）
   - 位置: (0.0, -1.5, 0.0)
   - 半径: 0.5
   - 演示更小的球体

### 单一形状场景

#### 球体场景（`--shape sphere`）
- 在原点创建单个球体
- 使用浅蓝色
- 适合观察球面上的均匀分布

#### 立方体场景（`--shape cube`）
- 在原点创建单个立方体
- 使用橙色
- 适合观察体积内的随机分布

## 项目结构

```
.
├── main.py                 # 主程序入口
├── gaussian_model.py       # 3D高斯模型定义
├── point_cloud.py          # 点云管理
├── camera.py               # 相机控制
├── renderer.py             # 渲染器（深度排序、alpha混合）
├── visualizer.py           # Matplotlib可视化
├── scene_manager.py        # 场景管理器
├── requirements.txt        # Python依赖
├── README.md              # 本文档
└── tests/                 # 测试文件
    ├── test_*.py          # 单元测试
    └── ...
```

## 技术细节

### 高斯函数

3D高斯函数定义为：
```
G(x) = exp(-0.5 * (x - μ)ᵀ Σ⁻¹ (x - μ))
```

其中：
- `x`: 3D空间中的点
- `μ`: 高斯的均值（位置）
- `Σ`: 协方差矩阵

### 协方差矩阵构建

协方差矩阵通过缩放和旋转构建：
```
Σ = R S Sᵀ Rᵀ
```

其中：
- `S`: 对角缩放矩阵 diag(sx, sy, sz)
- `R`: 从四元数派生的旋转矩阵

### 渲染流程

1. **深度排序**: 将所有高斯从相机视角按深度排序（从后到前）
2. **权重计算**: 对每个像素计算所有影响该像素的高斯的贡献
3. **Alpha混合**: 使用以下公式组合颜色：
   ```
   C = Σ(ci * αi * Π(1 - αj)) for j < i
   ```

## 开发和测试

### 运行测试

```bash
# 运行所有测试
python -m pytest

# 运行特定测试文件
python -m pytest test_gaussian_model.py

# 运行基于属性的测试
python -m pytest -v -k "property"
```

### 代码结构

项目采用模块化架构，每个组件负责特定功能：
- **Gaussian Model**: 单个3D高斯的表示和计算
- **Point Cloud**: 高斯集合的管理
- **Camera**: 相机参数和变换
- **Renderer**: 渲染算法实现
- **Visualizer**: 交互式可视化
- **Scene Manager**: 组件协调和状态管理

## 常见问题

### Q: 为什么我的场景看起来很稀疏？
A: 尝试增加 `--num-points` 参数的值，例如 `--num-points 200`。

### Q: 如何改变相机的初始位置？
A: 目前相机初始位置是固定的。您可以在启动后使用鼠标和键盘调整视图，然后按 'S' 保存截图。

### Q: 支持哪些图像格式？
A: 支持 PNG 和 JPEG 格式。如果未指定扩展名，默认使用 PNG。

### Q: 程序运行很慢怎么办？
A: 减少点数量（`--num-points`）或使用单一形状（`--shape sphere` 或 `--shape cube`）。

## 许可证

本项目仅用于教育和学习目的。

## 贡献

欢迎提交问题报告和改进建议！

## 参考资料

- [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
- [Gaussian Splatting 技术介绍](https://en.wikipedia.org/wiki/Gaussian_splatting)

---

**注意**: 本项目是一个简化的教学实现，主要用于理解3D高斯泼溅的基本概念。完整的生产级实现会包含更多优化和功能。
