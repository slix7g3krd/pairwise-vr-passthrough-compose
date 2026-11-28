# pairwise-vr-passthrough-compose

## 领域

游戏、图形与多媒体

## 主题

VR 彩色透视合成与深度重投影

## 说明

曝光同步、深度引导边缘、姿态重投影。

初始状态下 `graphics/passthrough.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
