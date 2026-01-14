# Design Document: 3D Gaussian Splatting Visualization

## Overview

本设计文档描述了一个用于学习和理解3D高斯泼溅（3D Gaussian Splatting）技术的Python可视化系统。该系统将实现3D高斯的基本数学表示、渲染算法和交互式可视化界面，帮助用户直观地理解这项先进的3D场景表示技术。

3D高斯泼溅是一种将3D场景表示为一组3D高斯函数的技术。每个高斯由位置（均值）、形状（协方差矩阵）、颜色和不透明度参数化。通过将这些高斯"泼溅"到2D图像平面上并进行alpha混合，可以实现高质量的实时渲染。

本系统将使用以下Python库：
- **NumPy**: 用于数值计算和矩阵运算
- **Matplotlib**: 用于3D可视化（mplot3d工具包）
- **SciPy**: 用于高斯函数计算和优化

## Architecture

系统采用模块化架构，分为以下主要组件：

```
┌─────────────────────────────────────────────────────────────┐
│                     Main Application                         │
│                  (gaussian_splatting_demo.py)               │
└────────────────────────┬────────────────────────────────────┘
                         │
         ┌───────────────┼───────────────┐
         │               │               │
         ▼               ▼               ▼
┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│   Gaussian  │  │  Renderer   │  │ Visualizer  │
│   Model     │  │             │  │             │
└─────────────┘  └─────────────┘  └─────────────┘
         │               │               │
         │               │               │
         ▼               ▼               ▼
┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│  Point      │  │  Camera     │  │  Scene      │
│  Cloud      │  │  Controller │  │  Manager    │
└─────────────┘  └─────────────┘  └─────────────┘
```

**组件职责：**

1. **Gaussian Model**: 表示单个3D高斯，包含位置、协方差、颜色和不透明度
2. **Point Cloud**: 管理多个高斯的集合
3. **Renderer**: 实现高斯泼溅渲染算法
4. **Camera Controller**: 处理相机变换和用户交互
5. **Visualizer**: 使用Matplotlib创建交互式3D可视化
6. **Scene Manager**: 协调所有组件并管理场景状态

## Components and Interfaces

### 1. Gaussian Model

**职责**: 表示单个3D高斯及其属性

**数据结构**:
```python
class Gaussian3D:
    position: np.ndarray      # 3D位置 (μ), shape (3,)
    scale: np.ndarray         # 缩放因子 (sx, sy, sz), shape (3,)
    rotation: np.ndarray      # 旋转四元数 (qr, qi, qj, qk), shape (4,)
    color: np.ndarray         # RGB颜色, shape (3,), 范围 [0, 1]
    opacity: float            # 不透明度 α, 范围 [0, 1]
```

**关键方法**:
- `compute_covariance_matrix()`: 从缩放和旋转计算协方差矩阵 Σ
- `evaluate(point)`: 计算给定点的高斯值
- `project_to_2d(camera)`: 将3D高斯投影到2D图像平面

**数学公式**:

3D高斯函数定义为：
```
G(x) = exp(-0.5 * (x - μ)ᵀ Σ⁻¹ (x - μ))
```

其中：
- `x` 是3D空间中的点
- `μ` 是高斯的均值（位置）
- `Σ` 是协方差矩阵

协方差矩阵通过缩放和旋转构建：
```
Σ = R S Sᵀ Rᵀ
```

其中：
- `S` 是对角缩放矩阵 diag(sx, sy, sz)
- `R` 是从四元数派生的旋转矩阵

### 2. Point Cloud Manager

**职责**: 管理多个高斯的集合并提供批量操作

**数据结构**:
```python
class GaussianPointCloud:
    gaussians: List[Gaussian3D]  # 高斯列表
    num_points: int              # 点的数量
```

**关键方法**:
- `add_gaussian(gaussian)`: 添加新的高斯
- `remove_gaussian(index)`: 移除指定高斯
- `get_positions()`: 返回所有高斯位置的数组
- `get_colors()`: 返回所有高斯颜色的数组
- `create_sphere(center, radius, num_points, color)`: 创建球形点云
- `create_cube(center, size, num_points, color)`: 创建立方体点云

### 3. Renderer

**职责**: 实现高斯泼溅渲染算法

**关键方法**:
- `render(point_cloud, camera)`: 渲染点云到图像
- `sort_by_depth(gaussians, camera)`: 按深度排序高斯（从后到前）
- `alpha_blend(colors, alphas)`: 执行alpha混合
- `compute_gaussian_weights(gaussians, pixels)`: 计算每个像素的高斯权重

**渲染流程**:
1. 将所有高斯从相机视角按深度排序
2. 对于每个像素，计算所有影响该像素的高斯的贡献
3. 使用alpha混合公式组合颜色：
   ```
   C = Σ(ci * αi * Π(1 - αj)) for j < i
   ```
   其中 ci 是颜色，αi 是不透明度

### 4. Camera Controller

**职责**: 管理相机参数和用户交互

**数据结构**:
```python
class Camera:
    position: np.ndarray      # 相机位置, shape (3,)
    target: np.ndarray        # 观察目标, shape (3,)
    up: np.ndarray            # 上方向, shape (3,)
    fov: float                # 视场角（度）
    aspect_ratio: float       # 宽高比
```

**关键方法**:
- `rotate(azimuth, elevation)`: 围绕目标旋转相机
- `zoom(factor)`: 缩放（改变到目标的距离）
- `pan(dx, dy)`: 平移相机和目标
- `get_view_matrix()`: 获取视图变换矩阵
- `get_projection_matrix()`: 获取投影矩阵

### 5. Visualizer

**职责**: 使用Matplotlib创建交互式3D可视化

**关键方法**:
- `initialize_plot()`: 设置Matplotlib 3D图形
- `update_display(point_cloud)`: 更新显示的点云
- `setup_event_handlers()`: 配置鼠标和键盘事件处理
- `save_screenshot(filename)`: 保存当前视图为图像
- `animate()`: 创建动画循环

**交互控制**:
- 鼠标拖动：旋转视图
- 鼠标滚轮：缩放
- 键盘方向键：平移视图
- 'S'键：保存截图
- 'R'键：重置视图

### 6. Scene Manager

**职责**: 协调所有组件并管理应用程序状态

**关键方法**:
- `initialize()`: 初始化所有组件
- `create_demo_scene()`: 创建演示场景
- `run()`: 启动可视化循环
- `handle_user_input(event)`: 处理用户输入事件
- `update()`: 更新场景状态

## Data Models

### Gaussian Parameters

每个高斯由以下参数完全定义：

```python
{
    "position": [x, y, z],           # 3D位置
    "scale": [sx, sy, sz],           # 各轴缩放
    "rotation": [qr, qi, qj, qk],    # 四元数旋转
    "color": [r, g, b],              # RGB颜色 [0, 1]
    "opacity": alpha                 # 不透明度 [0, 1]
}
```

### Scene Configuration

场景配置包含：

```python
{
    "gaussians": [Gaussian3D, ...],  # 高斯列表
    "camera": {
        "position": [x, y, z],
        "target": [x, y, z],
        "fov": 60.0
    },
    "rendering": {
        "resolution": [width, height],
        "background_color": [r, g, b]
    }
}
```

## Correctness Properties

*属性（Property）是关于系统行为的形式化陈述，应该在所有有效执行中保持为真。属性是人类可读规范和机器可验证正确性保证之间的桥梁。*


### Property 1: 高斯数据结构完整性
*对于任何*生成的高斯点，它应该包含所有必需的属性（position, color, scale, rotation, opacity），并且这些属性应该具有正确的类型、形状和值范围。
**Validates: Requirements 1.1, 1.3, 1.4, 1.5**

### Property 2: 可配置点数量
*对于任何*有效的点数量N，当请求生成N个高斯点时，系统应该返回恰好N个高斯点。
**Validates: Requirements 1.2**

### Property 3: 高斯函数在均值处的值
*对于任何*高斯，在其均值位置μ处评估高斯函数应该返回1（或接近1，考虑数值精度）。
**Validates: Requirements 2.1, 2.2**

### Property 4: 高斯函数值范围
*对于任何*高斯和任何3D点，计算的高斯函数值应该在[0, 1]范围内。
**Validates: Requirements 2.4**

### Property 5: 各向异性缩放独立性
*对于任何*高斯，改变一个轴的缩放参数不应该影响其他轴的缩放效果。
**Validates: Requirements 2.3**

### Property 6: 相机旋转保持距离
*对于任何*相机状态，执行旋转操作后，相机到目标的距离应该保持不变。
**Validates: Requirements 4.1**

### Property 7: 相机缩放保持方向
*对于任何*相机状态，执行缩放操作后，相机的观察方向（归一化）应该保持不变。
**Validates: Requirements 4.2**

### Property 8: 相机平移的一致性
*对于任何*相机状态和平移向量，平移操作应该使相机位置和目标位置移动相同的量。
**Validates: Requirements 4.3**

### Property 9: 深度排序的正确性
*对于任何*高斯集合和相机，排序后的高斯列表应该按照从相机的深度递增排序。
**Validates: Requirements 5.2**

### Property 10: 高斯权重随距离衰减
*对于任何*高斯，从其中心向外移动时，计算的权重应该单调递减。
**Validates: Requirements 5.3**

### Property 11: Alpha混合保持不透明度
*对于任何*一组高斯，使用alpha混合时，如果所有高斯的不透明度之和大于等于1，最终的alpha值应该接近1。
**Validates: Requirements 5.1, 5.5**

### Property 12: 几何形状点数量
*对于任何*请求的点数量N，生成几何形状（球体、立方体）应该产生N个高斯点。
**Validates: Requirements 6.2**

### Property 13: 错误输入不导致崩溃
*对于任何*无效的用户输入（如负数、超出范围的值、错误类型），系统应该优雅地处理而不抛出未捕获的异常。
**Validates: Requirements 7.5**

## Error Handling

系统应该处理以下错误情况：

### 1. 输入验证错误
- **无效的点数量**: 如果请求的点数量≤0或不是整数，抛出`ValueError`
- **无效的颜色值**: 如果颜色值不在[0, 1]范围内，自动裁剪到有效范围
- **无效的不透明度**: 如果不透明度不在[0, 1]范围内，自动裁剪到有效范围
- **无效的缩放值**: 如果缩放值≤0，抛出`ValueError`

### 2. 数学计算错误
- **奇异协方差矩阵**: 如果协方差矩阵不可逆，添加小的正则化项（如1e-6 * I）
- **数值溢出**: 在指数计算中使用裁剪防止溢出
- **除零错误**: 在归一化操作前检查零向量

### 3. 渲染错误
- **空点云**: 如果点云为空，显示空场景而不是崩溃
- **相机参数无效**: 如果相机参数导致退化视图，重置为默认值
- **内存不足**: 如果点数量过大，提供警告并限制渲染的点数

### 4. 文件I/O错误
- **保存失败**: 如果无法写入文件，捕获异常并显示错误消息
- **无效的文件格式**: 如果请求的格式不支持，回退到PNG格式
- **权限错误**: 如果没有写入权限，提示用户选择其他位置

### 5. 用户交互错误
- **无效的事件**: 忽略无法识别的事件类型
- **快速连续输入**: 使用防抖动机制避免过度更新
- **窗口关闭**: 优雅地清理资源并退出

## Testing Strategy

本项目将采用双重测试方法，结合单元测试和基于属性的测试（Property-Based Testing, PBT）来确保系统的正确性。

### 单元测试

单元测试用于验证特定示例、边界情况和错误条件：

**测试范围**:
1. **高斯模型测试**
   - 测试协方差矩阵计算的正确性（使用已知的旋转和缩放）
   - 测试边界情况：零缩放、单位旋转、极端不透明度值
   - 测试高斯评估在特定点的值

2. **点云管理测试**
   - 测试添加和删除高斯
   - 测试几何形状生成（球体、立方体）的特定配置
   - 测试空点云的处理

3. **相机控制测试**
   - 测试特定的旋转、缩放和平移操作
   - 测试视图和投影矩阵的计算
   - 测试边界情况：零距离、极端FOV值

4. **渲染器测试**
   - 测试深度排序的特定场景
   - 测试alpha混合的已知配置
   - 测试单个高斯和多个高斯的渲染

5. **错误处理测试**
   - 测试所有识别的错误条件
   - 验证错误消息的清晰性
   - 确保资源正确清理

### 基于属性的测试

基于属性的测试用于验证跨所有输入的通用属性：

**测试框架**: 使用Python的`hypothesis`库进行基于属性的测试

**测试配置**:
- 每个属性测试运行最少100次迭代
- 使用随机生成的输入覆盖广泛的输入空间
- 每个测试用注释标记对应的设计属性

**属性测试实现**:

1. **Property 1: 高斯数据结构完整性**
   ```python
   # Feature: 3d-gaussian-splatting-visualization, Property 1: 高斯数据结构完整性
   @given(num_points=st.integers(min_value=1, max_value=1000))
   def test_gaussian_structure_integrity(num_points):
       # 生成高斯并验证所有属性
   ```

2. **Property 2: 可配置点数量**
   ```python
   # Feature: 3d-gaussian-splatting-visualization, Property 2: 可配置点数量
   @given(n=st.integers(min_value=1, max_value=1000))
   def test_configurable_point_count(n):
       # 验证生成的点数量等于请求的数量
   ```

3. **Property 3-13**: 类似地为每个属性实现测试

**生成器策略**:
- **3D位置**: 在合理的边界框内生成（如[-10, 10]³）
- **颜色**: 在[0, 1]范围内生成RGB值
- **缩放**: 生成正值（如[0.1, 5.0]）
- **旋转**: 生成归一化的四元数
- **不透明度**: 在[0, 1]范围内生成

**测试组织**:
- 测试文件与源文件并置，使用`.test.py`后缀
- 属性测试和单元测试分开组织
- 使用pytest作为测试运行器

### 集成测试

虽然重点是单元测试和属性测试，但也包括一些集成测试：

1. **端到端场景测试**: 创建场景、渲染、保存图像的完整流程
2. **交互测试**: 模拟用户交互序列
3. **性能测试**: 验证大型点云的处理时间在可接受范围内

### 测试覆盖率目标

- 核心逻辑代码覆盖率 > 90%
- 所有公共API都有测试
- 所有错误处理路径都有测试
- 所有13个正确性属性都有对应的属性测试

### 持续测试

- 在每次代码更改后运行测试套件
- 使用CI/CD管道自动运行测试
- 属性测试失败时，保存反例以便调试
