# 总文档
## 文档的结构
本文档主要用python进行书写，当然也有转换出来的cpp版本    
建议使用可以查看md文件的应用以获得最佳的阅读体验
```
--Launch_Pad-Robomini-
|-----.vscode                        配置文件
|-----中期考核                        视频和每一个文档
|  |---1.靶的识别                     任务一
|  |---2.调用相机                     任务二
|  |---3.解算位姿                     任务三
|  |---4.仿真实现                     任务四
|
|-----data                           一些实际数据
|-----ros2_ws                        工作空间
|  |---open_cam                      打开是摄像头代码
|  |---rune_detector                 识别函数
|  |---rune_pose_solver              位姿解算
|  |---rune_pose_solver_interface    位姿结算的接口
|  |---robomini_vision               仿真实现
|    |---...                         Ros的一些东西
|    |---robomini_vision             代码的书写的位置
|    | |---angle_recorder.py         角度记录(测试分析用)
|    | |---calculate_of_air.py       带有空气的解算
|    | |---detect_of_buff.py         识别算法
|    | |---exchange_info.py          Ros的信息交换
|    | |---fitting_of_buff.py        EKF的中间函数
|    | |---geometry_of_world.py      解算算法
|    | |---myEKF.py                  原版EKF函数(只用一部分的功能)
|    | |---plot_angles.py            角度的画图函数(分析测试)
|    | |---processing.py             主程序

```
注：每一个功能包都有一个_cpp结尾的对应的功能包(Ai转的)
各个任务的报告：    
-->[1.靶的识别](./中期考核/1.靶的识别/技术文档.md)    
-->[2.调用摄像头](./中期考核/2.调用相机/技术文档.md)   
-->[3.位姿解算](./中期考核/3.解算位姿/技术文档.md)    
-->[4.仿真实现](./中期考核/4.仿真实现/计数文档.md)   