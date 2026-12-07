# 双星研究数据集 v4：三维示意图索引

8 类场景，每类 50 对序列，共 400 对。每组总览选用一条代表序列；每条序列都有自己的截图。

[图形化入口](index.html) · [8 类总览大图](overview_all.png) · [全部序列交互查看](../visualizations/threejs/index.html) · [图示说明](../visualizations/README.md)

|编号|场景|序列数|代表序列|截图|Three.js|数据|
|---|---|---|---|---|---|---|
|1|近基线对照|50|S0369|[截图](control/overview.png)|[交互查看](control/viewer.html)|[序列索引](control/README.md)|
|2|大基线与滚转|50|S0101|[截图](wide_baseline/overview.png)|[交互查看](wide_baseline/viewer.html)|[序列索引](wide_baseline/README.md)|
|3|指向变化与部分共同可见|50|S0114|[截图](pointing_partial/overview.png)|[交互查看](pointing_partial/viewer.html)|[序列索引](pointing_partial/README.md)|
|4|两侧非空但无共同身份|50|S0002|[截图](identity_negative/overview.png)|[交互查看](identity_negative/viewer.html)|[序列索引](identity_negative/README.md)|
|5|错时观测同一目标|50|S0300|[截图](asynchronous/overview.png)|[交互查看](asynchronous/viewer.html)|[序列索引](asynchronous/README.md)|
|6|轨迹投影交叉|50|S0332|[截图](projected_crossing/overview.png)|[交互查看](projected_crossing/viewer.html)|[序列索引](projected_crossing/README.md)|
|7|地球遮挡与地影中断|50|S0005|[截图](physical_interruption/overview.png)|[交互查看](physical_interruption/viewer.html)|[序列索引](physical_interruption/README.md)|
|8|传感器压力实验|50|S0232|[截图](sensor_stress/overview.png)|[交互查看](sensor_stress/viewer.html)|[序列索引](sensor_stress/README.md)|

图中位姿、身份、视线来自评测真值，仅供研究者理解场景。算法输入仍是两台单目相机的图像、标定和时间戳。
