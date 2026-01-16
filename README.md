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

### 基本渲染示例

#### 1. 使用Legacy模式快速预览

运行默认演示场景：
```bash
python main.py
```

或明确指定legacy模式：
```bash
python main.py --render-mode legacy
```

这将创建一个包含多个彩色几何形状的演示场景：
- 左侧红色球体
- 右侧蓝色立方体
- 上方绿色球体
- 下方黄色球体

#### 2. 使用Realistic模式渲染

使用完整的3D高斯泼溅渲染管线：
```bash
python main.py --render-mode realistic
```

这将：
- 使用真实的高斯泼溅算法
- 应用3D到2D投影
- 执行瓦片化渲染
- 生成高质量图像

#### 3. 保存渲染结果

```bash
python main.py --render-mode realistic --output rendered_scene.png
```

支持的图像格式：
- PNG（推荐，无损）
- JPEG（有损压缩）

### 从PLY加载示例

#### 1. 加载简单PLY文件

```bash
python main.py --ply-file example_scene.ply --render-mode realistic
```

#### 2. 加载并配置渲染参数

```bash
python main.py \
    --ply-file example_scene.ply \
    --render-mode realistic \
    --image-width 1920 \
    --image-height 1080 \
    --output high_res_render.png
```

#### 3. 使用不同的球谐度数

```bash
# 使用0度球谐（常数颜色）
python main.py --ply-file scene.ply --sh-degree 0

# 使用1度球谐（视角相关颜色）
python main.py --ply-file scene.ply --sh-degree 1
```

#### 4. 创建示例PLY文件

使用提供的脚本生成测试场景：
```bash
# 生成球体场景
python generate_example_ply.py --shape sphere --output sphere.ply

# 生成立方体场景
python generate_example_ply.py --shape cube --output cube.ply

# 生成完整演示场景
python generate_example_ply.py --shape demo --output demo_scene.ply
```

### 高级配置示例

#### 1. 调整瓦片大小

瓦片大小影响渲染性能和内存使用：

```bash
# 小瓦片（更好的并行性，但开销更大）
python main.py --tile-size 8 --render-mode realistic

# 大瓦片（减少开销，但并行性降低）
python main.py --tile-size 32 --render-mode realistic

# 默认瓦片大小（推荐）
python main.py --tile-size 16 --render-mode realistic
```

#### 2. 控制剔除策略

```bash
# 启用视锥体剔除（默认，推荐）
python main.py --enable-culling --render-mode realistic

# 禁用剔除（用于调试）
python main.py --no-culling --render-mode realistic
```

#### 3. 性能基准测试

```bash
# 运行性能测试
python main.py --benchmark --render-mode realistic

# 测试不同分辨率
python main.py --benchmark --image-width 800 --image-height 600
python main.py --benchmark --image-width 1920 --image-height 1080
python main.py --benchmark --image-width 3840 --image-height 2160
```

#### 4. 组合多个选项

完整的高质量渲染配置：
```bash
python main.py \
    --ply-file my_scene.ply \
    --render-mode realistic \
    --image-width 1920 \
    --image-height 1080 \
    --tile-size 16 \
    --enable-culling \
    --sh-degree 1 \
    --output final_render.png
```

### 演示脚本

项目包含多个演示脚本，展示不同功能：

#### 1. 真实渲染演示

```bash
python demo_realistic_rendering.py
```

这个脚本会：
- 对比legacy和realistic模式
- 展示渲染质量差异
- 保存对比图像

#### 2. 性能基准测试

```bash
python demo_performance_benchmark.py
```

测试内容：
- 不同场景大小的渲染时间
- 不同分辨率的性能
- Numba JIT优化效果
- 生成性能报告

#### 3. 相机扩展演示

```bash
python demo_camera_extensions.py
```

展示：
- 视图矩阵计算
- 投影矩阵计算
- Jacobian矩阵计算
- 不同相机参数的效果

#### 4. 光栅化器演示

```bash
python demo_rasterizer.py
```

演示：
- 3D到2D投影
- 协方差矩阵投影
- 特征值计算
- 影响半径计算

#### 5. 瓦片渲染器演示

```bash
python demo_tile_renderer.py
```

展示：
- 瓦片网格划分
- 高斯到瓦片分配
- 深度排序
- 瓦片渲染过程

#### 6. 场景管理器演示

```bash
python demo_scene_manager.py
```

演示：
- 场景加载和管理
- 高斯基元操作
- 相机控制
- 渲染配置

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

## 性能优化

本项目实现了多种性能优化技术，以实现高效的实时渲染。

### Numba JIT优化

#### 什么是Numba？

Numba是一个即时（JIT）编译器，可以将Python代码编译为优化的机器码。本项目使用Numba优化性能关键的函数。

#### 优化的函数

以下函数使用了Numba JIT编译：

**光栅化器（Rasterizer）**：
- `compute_eigenvalues()` - 特征值计算
- `evaluate_gaussian_2d()` - 2D高斯评估
- `compute_covariance_3d()` - 3D协方差计算

**瓦片渲染器（Tile Renderer）**：
- `render_tile_kernel()` - 瓦片渲染内核
- `alpha_blend()` - Alpha混合

**球谐函数（Spherical Harmonics）**：
- `evaluate_sh_degree_0()` - 0度球谐评估
- `evaluate_sh_degree_1()` - 1度球谐评估

**批量操作**：
- `project_gaussians_batch()` - 批量投影
- `frustum_cull_batch()` - 批量剔除

#### 性能提升

使用Numba JIT优化后的性能提升：
- **特征值计算**: 约5-10倍加速
- **高斯评估**: 约10-20倍加速
- **瓦片渲染**: 约3-5倍加速
- **整体渲染**: 约2-4倍加速

#### 使用建议

1. **首次运行较慢**: Numba需要编译函数，首次运行会较慢
2. **后续运行快速**: 编译后的代码会被缓存
3. **禁用JIT**: 如果遇到问题，可以设置环境变量 `NUMBA_DISABLE_JIT=1`

### 瓦片大小选择

瓦片大小是性能和内存使用之间的权衡。

#### 推荐配置

| 场景规模 | 瓦片大小 | 说明 |
|---------|---------|------|
| 小场景（<10K高斯） | 16×16 | 默认，平衡性能和内存 |
| 中场景（10K-100K） | 16×16 | 推荐，最佳性能 |
| 大场景（>100K） | 32×32 | 减少开销 |
| 高分辨率渲染 | 16×16 | 更好的并行性 |
| 低内存设备 | 8×8 | 减少内存峰值 |

#### 瓦片大小的影响

**小瓦片（8×8）**：
- ✅ 更好的并行性
- ✅ 更低的内存峰值
- ❌ 更多的瓦片管理开销
- ❌ 更多的边界处理

**中等瓦片（16×16）**：
- ✅ 平衡的性能
- ✅ 适中的内存使用
- ✅ 推荐用于大多数场景

**大瓦片（32×32）**：
- ✅ 减少瓦片管理开销
- ✅ 更少的边界处理
- ❌ 较差的并行性
- ❌ 更高的内存峰值

#### 如何选择

```bash
# 测试不同瓦片大小
python main.py --tile-size 8 --benchmark
python main.py --tile-size 16 --benchmark
python main.py --tile-size 32 --benchmark
```

选择渲染时间最短的配置。

### 剔除策略

视锥体剔除可以显著提高渲染性能，特别是对于大场景。

#### 剔除类型

1. **深度剔除**
   - 移除相机后方的高斯（z < near）
   - 性能提升：约10-30%

2. **不透明度剔除**
   - 移除几乎透明的高斯（α < 0.01）
   - 性能提升：约5-15%

3. **边界剔除**
   - 移除完全在视野外的高斯
   - 性能提升：约20-50%（取决于场景）

#### 剔除效果

| 场景类型 | 剔除率 | 性能提升 |
|---------|-------|---------|
| 密集场景 | 20-40% | 1.3-1.7× |
| 稀疏场景 | 40-60% | 1.7-2.5× |
| 大视野 | 10-30% | 1.1-1.5× |
| 小视野 | 50-80% | 2.0-5.0× |

#### 使用建议

```bash
# 始终启用剔除（推荐）
python main.py --enable-culling

# 仅在调试时禁用
python main.py --no-culling
```

### 早停优化

Alpha混合的早停优化可以减少不必要的计算。

#### 工作原理

当累积不透明度达到阈值（默认0.99）时，停止混合后续高斯：

```python
if accumulated_alpha >= 0.99:
    break  # 后续高斯贡献可忽略
```

#### 性能影响

- **密集场景**: 约20-40%加速
- **稀疏场景**: 约5-10%加速
- **高重叠区域**: 约30-50%加速

#### 配置

早停阈值在代码中硬编码为0.99，这是经验最优值。

### 批量操作

批量处理多个高斯可以利用NumPy的向量化和Numba的并行化。

#### 批量投影

```python
# 单个投影（慢）
for gaussian in gaussians:
    projected = rasterizer.project_gaussian_to_2d(gaussian)

# 批量投影（快）
projected_batch = rasterizer.project_gaussians_batch(gaussians)
```

性能提升：约2-3倍

#### 批量剔除

```python
# 批量剔除
valid_mask = rasterizer.frustum_cull_batch(gaussians)
valid_gaussians = gaussians[valid_mask]
```

性能提升：约3-5倍

### 内存优化

#### 内存使用估算

对于N个高斯，分辨率W×H：

```
内存使用 ≈ N × 200 bytes + W × H × 12 bytes
```

示例：
- 10K高斯，1920×1080: 约25 MB
- 100K高斯，1920×1080: 约220 MB
- 1M高斯，1920×1080: 约2 GB

#### 减少内存使用

1. **使用较小的瓦片**: 减少内存峰值
2. **启用剔除**: 减少处理的高斯数量
3. **降低分辨率**: 减少图像缓冲区大小
4. **使用float32**: 而不是float64（已默认）

### 性能基准测试

#### 运行基准测试

```bash
# 基本基准测试
python demo_performance_benchmark.py

# 详细基准测试
python demo_performance_benchmark.py --detailed

# 对比优化效果
python demo_performance_benchmark.py --compare-optimizations
```

#### 典型性能数据

在现代CPU上（Intel i7或AMD Ryzen 7）：

| 场景规模 | 分辨率 | 渲染时间 | FPS |
|---------|-------|---------|-----|
| 1K高斯 | 800×600 | ~50ms | ~20 |
| 10K高斯 | 800×600 | ~200ms | ~5 |
| 10K高斯 | 1920×1080 | ~500ms | ~2 |
| 100K高斯 | 1920×1080 | ~5s | ~0.2 |

注：使用Numba JIT优化和所有剔除策略。

### 性能调优建议

#### 1. 快速预览

```bash
python main.py \
    --render-mode realistic \
    --image-width 640 \
    --image-height 480 \
    --tile-size 16 \
    --enable-culling
```

#### 2. 高质量渲染

```bash
python main.py \
    --render-mode realistic \
    --image-width 1920 \
    --image-height 1080 \
    --tile-size 16 \
    --enable-culling \
    --sh-degree 1
```

#### 3. 超高分辨率

```bash
python main.py \
    --render-mode realistic \
    --image-width 3840 \
    --image-height 2160 \
    --tile-size 32 \
    --enable-culling
```

#### 4. 调试模式

```bash
python main.py \
    --render-mode realistic \
    --no-culling \
    --tile-size 16
```

### 故障排除

#### Numba相关问题

**问题**: 首次运行很慢
- **解决**: 正常现象，Numba需要编译函数

**问题**: Numba编译错误
- **解决**: 设置 `NUMBA_DISABLE_JIT=1` 禁用JIT

**问题**: 结果不一致
- **解决**: 检查Numba版本，确保使用最新版本

#### 内存问题

**问题**: 内存不足
- **解决**: 减少瓦片大小或降低分辨率

**问题**: 内存泄漏
- **解决**: 确保正确释放NumPy数组

#### 性能问题

**问题**: 渲染太慢
- **解决**: 启用剔除，使用较大瓦片，降低分辨率

**问题**: 剔除过于激进
- **解决**: 调整剔除阈值或禁用某些剔除策略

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

## 渲染管线详解

本项目实现了完整的3D高斯泼溅渲染管线，从PLY点云文件到最终的2D图像。以下是详细的渲染流程：

### 渲染管线流程图

```mermaid
graph TD
    A[加载PLY文件] --> B[初始化高斯基元]
    B --> C[视锥体剔除]
    C --> D[3D到2D投影]
    D --> E[计算影响半径]
    E --> F[瓦片分配]
    F --> G[深度排序]
    G --> H[光栅化渲染]
    H --> I[输出图像]
    
    style A fill:#e1f5ff
    style B fill:#e1f5ff
    style C fill:#fff4e1
    style D fill:#ffe1e1
    style E fill:#ffe1e1
    style F fill:#f0e1ff
    style G fill:#f0e1ff
    style H fill:#e1ffe1
    style I fill:#e1ffe1
```

### 渲染步骤详解

#### 1. 加载PLY文件
- 从PLY格式文件读取点云数据
- 解析位置、颜色、法线等属性
- 支持标准PLY格式和扩展格式

#### 2. 初始化高斯基元
- 为每个点创建一个3D高斯
- **位置**: 直接使用点的坐标
- **颜色**: 从点颜色或球谐系数初始化
- **尺度**: 基于最近邻距离计算初始尺度
- **旋转**: 初始化为单位四元数（无旋转）
- **不透明度**: 从PLY文件读取或设置默认值

#### 3. 视锥体剔除
移除不可见的高斯以提高性能：
- **深度测试**: 剔除相机后方的高斯（z < near）
- **不透明度测试**: 剔除几乎透明的高斯（α < 0.01）
- **边界测试**: 剔除完全在视野外的高斯

#### 4. 3D到2D投影
将3D高斯椭球投影到2D图像平面：

**步骤a: 计算Jacobian矩阵**
```
J = [[fx/tz,  0,      -fx*tx/tz²],
     [0,      fy/tz,  -fy*ty/tz²],
     [0,      0,      0          ]]
```
其中 `(tx, ty, tz)` 是点在视图空间的坐标，`fx, fy` 是焦距。

**步骤b: 计算3D协方差矩阵**
```
Σ₃ᴅ = R S Sᵀ Rᵀ
```
其中 `R` 是旋转矩阵，`S` 是尺度矩阵。

**步骤c: 投影协方差到2D**
```
Σ₂ᴅ = J W Σ₃ᴅ Wᵀ Jᵀ
```
其中 `W` 是视图矩阵。

**步骤d: 添加正则化**
```
Σ₂ᴅ = Σ₂ᴅ + 0.3 × I
```
防止数值不稳定。

#### 5. 计算影响半径
确定每个高斯影响的像素范围：
- 计算2D协方差矩阵的特征值 `λ₁, λ₂`
- 影响半径: `r = 3 × √(max(λ₁, λ₂))`
- 这对应于3σ范围，包含99.7%的高斯分布

#### 6. 瓦片分配
将图像分成小块（默认16×16像素）并行渲染：
- 计算每个高斯覆盖的瓦片范围
- 构建瓦片到高斯的映射表
- 每个瓦片独立渲染，支持并行化

#### 7. 深度排序
对每个瓦片内的高斯按深度排序：
- 从后到前排序（画家算法）
- 确保正确的遮挡关系
- 为alpha混合做准备

#### 8. 光栅化渲染
对每个像素执行以下操作：

**步骤a: 评估高斯权重**
```
w = exp(-0.5 × (x - μ)ᵀ Σ⁻¹ (x - μ))
```
其中 `x` 是像素位置，`μ` 是高斯中心。

**步骤b: 评估球谐函数获取颜色**
```
C = Σ(sh_coeffs[i] × Y[i](view_dir))
```
其中 `Y[i]` 是球谐基函数。

**步骤c: Alpha混合**
```
C_final = Σ(c_i × α_i × ∏(1 - α_j)) for j < i
```
从前到后累积颜色。

**步骤d: 早停优化**
当累积不透明度 ≥ 0.99 时停止混合。

#### 9. 输出图像
- 组合所有瓦片到最终图像
- 输出格式: NumPy数组 `(H, W, 3)`
- 颜色范围: `[0, 1]`

### 渲染模式

本项目支持两种渲染模式：

#### Legacy模式（`--render-mode legacy`）
- 使用Matplotlib 3D散点图
- 简单快速，适合快速预览
- 不支持真实的高斯泼溅效果

#### Realistic模式（`--render-mode realistic`）
- 完整的3D高斯泼溅渲染管线
- 支持球谐函数颜色
- 支持瓦片化并行渲染
- 生成高质量的渲染图像

## 数学原理

### 3D高斯表示

3D高斯泼溅使用3D高斯函数来表示场景中的每个点。一个3D高斯由以下参数完全定义：

#### 高斯函数定义

3D高斯函数的数学表达式为：

```
G(x) = exp(-0.5 × (x - μ)ᵀ Σ⁻¹ (x - μ))
```

其中：
- **x**: 3D空间中的任意点 `(x, y, z)`
- **μ**: 高斯的均值向量（中心位置）`(μₓ, μᵧ, μᵤ)`
- **Σ**: 3×3协方差矩阵，定义高斯的形状和方向
- **Σ⁻¹**: 协方差矩阵的逆（精度矩阵）

#### 高斯参数

每个3D高斯由以下参数表示：

1. **位置（Position）**: `μ ∈ ℝ³`
   - 高斯在3D空间中的中心点

2. **尺度（Scale）**: `s = (sₓ, sᵧ, sᵤ) ∈ ℝ³₊`
   - 沿三个主轴的拉伸程度
   - 必须为正值

3. **旋转（Rotation）**: `q = (qᵣ, qᵢ, qⱼ, qₖ) ∈ ℝ⁴`
   - 使用单位四元数表示
   - 满足 `‖q‖ = 1`

4. **颜色（Color）**: 
   - 简单模式: `c = (r, g, b) ∈ [0,1]³`
   - 球谐模式: 球谐系数数组

5. **不透明度（Opacity）**: `α ∈ [0,1]`
   - 控制高斯的透明度

### 协方差矩阵分解

协方差矩阵 `Σ` 定义了高斯的形状和方向。我们使用尺度和旋转参数来构建它：

#### 分解公式

```
Σ = R S Sᵀ Rᵀ
```

其中：
- **S**: 尺度矩阵（对角矩阵）
- **R**: 旋转矩阵（正交矩阵）

#### 尺度矩阵

尺度矩阵是对角矩阵：

```
S = [sₓ  0   0 ]
    [0   sᵧ  0 ]
    [0   0   sᵤ]
```

由于 `Sᵀ = S`（对角矩阵的转置等于自身），我们有：

```
S Sᵀ = [sₓ²  0    0  ]
       [0    sᵧ²  0  ]
       [0    0    sᵤ²]
```

#### 旋转矩阵

从单位四元数 `q = (qᵣ, qᵢ, qⱼ, qₖ)` 构建旋转矩阵：

```
R = [1-2(qⱼ²+qₖ²)   2(qᵢqⱼ-qₖqᵣ)   2(qᵢqₖ+qⱼqᵣ)]
    [2(qᵢqⱼ+qₖqᵣ)   1-2(qᵢ²+qₖ²)   2(qⱼqₖ-qᵢqᵣ)]
    [2(qᵢqₖ-qⱼqᵣ)   2(qⱼqₖ+qᵢqᵣ)   1-2(qᵢ²+qⱼ²)]
```

旋转矩阵的性质：
- **正交性**: `R Rᵀ = Rᵀ R = I`
- **行列式**: `det(R) = 1`
- **逆矩阵**: `R⁻¹ = Rᵀ`

#### 完整协方差矩阵

将旋转和尺度组合：

```
Σ = R S² Rᵀ
```

这个分解的优点：
- **参数化简单**: 只需7个参数（3个尺度 + 4个四元数）
- **保证正定**: 由于 `S² > 0` 且 `R` 是正交矩阵
- **物理意义清晰**: 尺度控制大小，旋转控制方向

### 投影公式

将3D高斯投影到2D图像平面是渲染的核心步骤。

#### 透视投影

给定相机参数，3D点 `p = (x, y, z)` 投影到2D屏幕坐标：

```
u = (fₓ × x) / z + cₓ
v = (fᵧ × y) / z + cᵧ
```

其中：
- `fₓ, fᵧ`: 焦距（像素单位）
- `cₓ, cᵧ`: 主点坐标（图像中心）
- `z`: 深度（必须 > 0）

#### Jacobian矩阵

投影变换的Jacobian矩阵描述了3D空间中的微小变化如何影响2D投影：

```
J = ∂(u,v)/∂(x,y,z) = [fₓ/z    0      -fₓx/z²]
                       [0       fᵧ/z   -fᵧy/z²]
```

扩展到齐次坐标（4×4矩阵）：

```
J = [fₓ/z   0      -fₓx/z²   0]
    [0      fᵧ/z   -fᵧy/z²   0]
    [0      0       0         0]
    [0      0       0         0]
```

#### 协方差投影

3D协方差矩阵 `Σ₃ᴅ` 投影到2D协方差矩阵 `Σ₂ᴅ` 的公式：

```
Σ₂ᴅ = J W Σ₃ᴅ Wᵀ Jᵀ
```

其中：
- **W**: 视图矩阵（世界坐标到相机坐标）
- **J**: Jacobian矩阵（相机坐标到屏幕坐标）

**步骤详解**：

1. **变换到视图空间**: `Σ_view = W Σ₃ᴅ Wᵀ`
2. **应用投影**: `Σ₄ᴅ = J Σ_view Jᵀ`
3. **提取2×2子矩阵**: `Σ₂ᴅ = Σ₄ᴅ[0:2, 0:2]`
4. **添加正则化**: `Σ₂ᴅ = Σ₂ᴅ + 0.3 × I`

正则化项的作用：
- 防止协方差矩阵奇异（不可逆）
- 提高数值稳定性
- 避免除零错误

#### 2D高斯评估

投影后的2D高斯函数：

```
G₂ᴅ(p) = exp(-0.5 × (p - μ₂ᴅ)ᵀ Σ₂ᴅ⁻¹ (p - μ₂ᴅ))
```

其中：
- **p**: 像素位置 `(u, v)`
- **μ₂ᴅ**: 投影后的中心位置
- **Σ₂ᴅ⁻¹**: 2D协方差逆矩阵（conic matrix）

**马氏距离**：

```
d² = (p - μ₂ᴅ)ᵀ Σ₂ᴅ⁻¹ (p - μ₂ᴅ)
```

这是考虑了协方差的距离度量，推广了欧氏距离。

#### 特征值和影响半径

2D协方差矩阵的特征值决定了椭圆的形状：

对于矩阵：
```
Σ₂ᴅ = [a  b]
      [b  c]
```

特征值计算公式：
```
λ₁ = 0.5 × (a + c + √((a-c)² + 4b²))
λ₂ = 0.5 × (a + c - √((a-c)² + 4b²))
```

其中 `λ₁ ≥ λ₂`。

**影响半径**：
```
r = 3 × √(λ₁)
```

这对应于3σ范围，包含99.7%的高斯质量。

### 球谐函数

球谐函数用于表示视角相关的颜色，实现更真实的光照效果。

#### 球谐基函数

**0度（常数）**：
```
Y₀⁰ = 0.28209479177387814
```

**1度（线性）**：
```
Y₁⁻¹ = 0.4886025119029199 × y
Y₁⁰  = 0.4886025119029199 × z
Y₁¹  = 0.4886025119029199 × x
```

其中 `(x, y, z)` 是归一化的视角方向向量。

#### 颜色评估

给定球谐系数 `sh_coeffs` 和视角方向 `d`：

**0度（常数颜色）**：
```
C = sh_coeffs[0] × Y₀⁰
```

**1度（视角相关）**：
```
C = sh_coeffs[0] × Y₀⁰ +
    sh_coeffs[1] × Y₁⁻¹ +
    sh_coeffs[2] × Y₁⁰ +
    sh_coeffs[3] × Y₁¹
```

最终颜色需要裁剪到 `[0, 1]` 范围。

### Alpha混合

多个半透明高斯的颜色混合使用以下公式：

#### 前到后混合

```
C_final = Σᵢ (cᵢ × αᵢ × Tᵢ)
```

其中：
- **cᵢ**: 第i个高斯的颜色
- **αᵢ**: 第i个高斯的不透明度
- **Tᵢ**: 透射率（前面所有层的累积透明度）

#### 透射率计算

```
Tᵢ = ∏ⱼ₍ⱼ<ᵢ₎ (1 - αⱼ)
```

递归形式：
```
T₀ = 1
Tᵢ = Tᵢ₋₁ × (1 - αᵢ₋₁)
```

#### 累积不透明度

```
α_accumulated = 1 - Tₙ = 1 - ∏ⱼ (1 - αⱼ)
```

当 `α_accumulated ≥ 0.99` 时可以提前停止混合（早停优化）。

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

### 学术论文

#### 3D Gaussian Splatting

**主要论文**：
- Kerbl, B., Kopanas, G., Leimkühler, T., & Drettakis, G. (2023). 
  **3D Gaussian Splatting for Real-Time Radiance Field Rendering**. 
  *ACM Transactions on Graphics*, 42(4).
  - [论文链接](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/3d_gaussian_splatting_high.pdf)
  - [项目主页](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
  - [GitHub代码](https://github.com/graphdeco-inria/gaussian-splatting)

**核心贡献**：
- 使用3D高斯表示场景
- 可微分的瓦片化光栅化器
- 快速的梯度优化方法
- 实时渲染性能

#### EWA Splatting

**基础论文**：
- Zwicker, M., Pfister, H., Van Baar, J., & Gross, M. (2001).
  **EWA Splatting**.
  *IEEE Transactions on Visualization and Computer Graphics*, 8(3), 223-238.
  - [论文链接](https://www.cs.umd.edu/~zwicker/publications/EWASplatting-TVCG02.pdf)

**核心概念**：
- 椭圆加权平均（Elliptical Weighted Average）
- 高质量的点云渲染
- 协方差矩阵投影
- 抗锯齿技术

**相关论文**：
- Zwicker, M., Pfister, H., Van Baar, J., & Gross, M. (2002).
  **Surface Splatting**.
  *SIGGRAPH 2001*.

#### 球谐函数

**应用论文**：
- Ramamoorthi, R., & Hanrahan, P. (2001).
  **An Efficient Representation for Irradiance Environment Maps**.
  *SIGGRAPH 2001*.
  - 介绍球谐函数在图形学中的应用

- Green, R. (2003).
  **Spherical Harmonic Lighting: The Gritty Details**.
  *Game Developers Conference*.
  - [技术文档](http://www.research.scea.com/gdc2003/spherical-harmonic-lighting.pdf)

**数学基础**：
- 球谐函数是球面上的正交基函数
- 用于表示球面函数（如光照、颜色）
- 支持快速旋转和卷积操作

### 技术资源

#### 官方实现

1. **原始CUDA实现**
   - [gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)
   - CUDA/C++实现，最高性能
   - 包含训练和渲染代码

2. **其他实现**
   - [gsplat](https://github.com/nerfstudio-project/gsplat) - PyTorch实现
   - [taichi-splatting](https://github.com/wanmeihuali/taichi_3d_gaussian_splatting) - Taichi实现
   - [WebGL实现](https://github.com/antimatter15/splat) - 浏览器中运行

#### 教程和博客

1. **技术博客**
   - [3D Gaussian Splatting 详解](https://huggingface.co/blog/gaussian-splatting)
   - [Understanding 3D Gaussian Splatting](https://towardsdatascience.com/3d-gaussian-splatting-explained)

2. **视频教程**
   - [Two Minute Papers - 3D Gaussian Splatting](https://www.youtube.com/watch?v=T_kXY43VZnk)
   - [Gaussian Splatting Explained](https://www.youtube.com/watch?v=HVv_IQKlafQ)

3. **交互式演示**
   - [在线演示](https://antimatter15.com/splat/)
   - [Colab笔记本](https://colab.research.google.com/github/camenduru/gaussian-splatting-colab)

#### 数学参考

1. **线性代数**
   - Gilbert Strang. *Introduction to Linear Algebra*
   - 协方差矩阵、特征值分解

2. **计算机图形学**
   - Peter Shirley. *Fundamentals of Computer Graphics*
   - 投影变换、光栅化

3. **概率论**
   - 多元高斯分布
   - 协方差矩阵的性质

#### 相关技术

1. **Neural Radiance Fields (NeRF)**
   - [NeRF论文](https://www.matthewtancik.com/nerf)
   - 3D场景表示的另一种方法
   - 高斯泼溅可以看作NeRF的显式版本

2. **Point-Based Rendering**
   - [Point-Based Graphics](https://www.pointbasedgraphics.org/)
   - 点云渲染的经典方法

3. **Differentiable Rendering**
   - [PyTorch3D](https://pytorch3d.org/)
   - [Kaolin](https://github.com/NVIDIAGameWorks/kaolin)

### 数据集

#### 公开数据集

1. **Mip-NeRF 360**
   - [下载链接](https://jonbarron.info/mipnerf360/)
   - 室内外场景
   - 高质量多视角图像

2. **Tanks and Temples**
   - [下载链接](https://www.tanksandtemples.org/)
   - 大规模室外场景
   - 标准评估基准

3. **DTU Dataset**
   - [下载链接](https://roboimagedata.compute.dtu.dk/)
   - 受控环境下的物体扫描
   - 精确的相机标定

#### PLY文件格式

- [PLY格式规范](http://paulbourke.net/dataformats/ply/)
- [plyfile Python库](https://github.com/dranjan/python-plyfile)

### 工具和库

#### Python库

1. **NumPy** - 数值计算
   - [文档](https://numpy.org/doc/)
   - 矩阵运算、向量化

2. **Numba** - JIT编译
   - [文档](https://numba.pydata.org/)
   - 性能优化

3. **Matplotlib** - 可视化
   - [文档](https://matplotlib.org/)
   - 3D绘图

4. **Hypothesis** - 属性测试
   - [文档](https://hypothesis.readthedocs.io/)
   - 基于属性的测试

#### 开发工具

1. **pytest** - 测试框架
   - [文档](https://docs.pytest.org/)

2. **Git** - 版本控制
   - [Pro Git书籍](https://git-scm.com/book/zh/v2)

### 社区资源

#### 论坛和讨论

1. **GitHub Discussions**
   - [官方仓库讨论区](https://github.com/graphdeco-inria/gaussian-splatting/discussions)

2. **Reddit**
   - [r/computergraphics](https://www.reddit.com/r/computergraphics/)
   - [r/MachineLearning](https://www.reddit.com/r/MachineLearning/)

3. **Discord**
   - NeRF/3DGS社区服务器

#### 相关会议

1. **SIGGRAPH** - 计算机图形学顶会
2. **CVPR** - 计算机视觉顶会
3. **ICCV** - 计算机视觉国际会议
4. **ECCV** - 欧洲计算机视觉会议

### 扩展阅读

#### 高级主题

1. **动态场景**
   - 4D Gaussian Splatting
   - 时间一致性

2. **压缩技术**
   - 高斯基元压缩
   - 层次化表示

3. **编辑和操作**
   - 场景编辑
   - 物体移除/添加

4. **物理模拟**
   - 与物理引擎集成
   - 可变形物体

#### 应用领域

1. **虚拟现实/增强现实**
   - 实时渲染
   - 空间计算

2. **游戏开发**
   - 场景重建
   - 资产生成

3. **电影制作**
   - 视觉效果
   - 虚拟制片

4. **机器人视觉**
   - 3D感知
   - 导航和定位

---

**注意**: 本项目是一个简化的教学实现，主要用于理解3D高斯泼溅的基本概念。完整的生产级实现会包含更多优化和功能。
