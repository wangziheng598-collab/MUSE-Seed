# MUSE-Seed 4.0 · 协作工坊

一个用 PyTorch 实现的双智能体实验。侦察员知道目标，执行者知道自己能用哪些工具。两者通过四种离散符号和一位求助信号完成交付，不依赖大语言模型或在线服务。

![协作工坊桌面界面，展示工作台、通信符号、工具选择和自身能力估计](v4/preview.png)

## 试一试

先暂停，点 **干扰通信**。程序会改动第一个符号。观察紫框选中的物体如何变化，再点 **恢复通信**。点 **更换执行器** 可以检验执行者会不会根据新的出力调整档位或请求协助。

例如，消息“△ △ ○ △”表示以紫色菱形为参照，向上移动一格，再向右移动一格。执行者还需要找到工具，解除目标的机关，最后把物体送到交付口。

## 安装与运行

仓库已包含运行所需的模型权重和基准存档。运行桌面程序只需要 CPU。已在 Windows、Python 3.14 和 PyTorch 2.14.1 CPU 环境验证。请使用带 Tkinter 的 Python，并在项目根目录运行以下 PowerShell 命令。

~~~powershell
git clone https://github.com/wangziheng598-collab/MUSE-Seed.git
cd MUSE-Seed
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -I -B v4/desktop.py
~~~

安装后也可双击 [v4/Start.bat](v4/Start.bat)。运行中的世界每 240 步保存一次。暂停和正常退出时也会保存。实时存档只保存在本地。首次安装可能需要下载较大的 PyTorch 包。

## 实验结果

| 测试 | 结果 |
| --- | ---: |
| 未见过的属性和方向组合，32,768 题 | 99.30% 的方案可行 |
| 同一批题关闭通信 | 4.56% 的方案可行 |
| 从 4×4 扩大到 6×6 工作台，16,384 题 | 99.32% 的方案可行 |
| 三组连续世界任务，含实际移动与交付 | 192 次交付成功，其中 43 次由搭档协助 |

方案测试只判断目标和工具选择，连续世界测试还会检查移动、取物和协作。物体属性及邻接关系由模拟器提供。符号位置、动作规则和求助信号预先定义，训练采用监督信号。该实验展示了关系操作的复用和信息不对称条件下的协作，未验证自主发明语法或通用视觉理解。

## 复测与代码

双击 [v4/Verify.bat](v4/Verify.bat)，或在安装依赖的环境里运行以下命令。前两项可在无图形界面的环境运行，最后一项需要桌面。

~~~bash
python -I -B v4/verify.py
python -I -B v4/benchmark.py
python -I -B v4/desktop.py --test
~~~

- [运行说明与重新训练](v4/README.md) · [完整实验记录和通信码表](v4/RESULTS.md)
- [双智能体网络](v4/team.py) · [连续世界](v4/arena.py) · [训练脚本](v4/train.py)
- [独立测试](v4/benchmark.py) · [扩大工作台](v4/transfer.py) · [连续交付复测](v4/replicas.py)

lab、v0.2、v2、v3 目录保留了 v4 依赖的早期模块及权重。请保留它们的相对路径。重新训练需要支持 BF16 的 NVIDIA GPU 和 CUDA 版 PyTorch。
