机器学习大作业 | ECG5000 与 BBC 新闻五分类
解压后在本目录打开 Anaconda Prompt。已在 ai_study 中实际训练，无需联网下载数据。
先核对现有文件（不训练）
    conda activate ai_study
    python verify.py

完整复现（会覆盖同名实验输出，建议在副本中运行）
    python ecg.py
    python news.py
    python plots.py
    python verify.py
也可以直接运行 python run_all.py。Word 是本次实验的静态记录，重跑不会修改报告。
PyTorch 自动选择 CUDA 或 CPU。不同硬件、驱动和库版本可能产生数值差异。
中文绘图使用微软雅黑，其他系统可安装 Noto Sans CJK SC。
实测 Python 3.11.14，核心依赖见 requirements.txt。已有环境不需重装。

文件索引
data/ECG5000_TRAIN.txt、ECG5000_TEST.txt  空白分隔，无表头，类别在第一列。
data/bbc_train.csv、bbc_val.csv、bbc_test.csv  含 category 和 text，分别用于训练、选轮次和测试。
figures/  12 张 PNG，含全部模型的混淆矩阵、样本分布、训练曲线及对比图。
results/metrics.csv  统一测试指标。各模型同名 CSV 为逐类报告，accuracy 行按 sklearn 文本格式放在 f1-score 列。
results/*_predictions.csv  与对应测试集行序一致。RF_opt 为主实验，KNN_extra 是查看初次测试后追加的探索性实验。
results/ecg_cv.csv、ecg_grid.csv、knn_grid.csv、ecg_learning.csv  折内记录与参数搜索。
results/cluster_train.csv、clusters.csv  训练簇与类别交叉表、测试簇编号。
results/news_history.csv、vocab.json  两组各 30 轮，词表编号 0 为补齐、1 为未登录词，二者不列在词表中。
随机种子 42。每轮根据验证集宏平均 F1 保存当前最佳模型到内存，结束后统一测试。无需预训练模型。

数据出处（仅用于本次课程实验，原始内容权利归相应权利人）
https://www.timeseriesclassification.com/aeon-toolkit/ECG5000.zip
原包 SHA256 41F6DE20AC895E9CE31753860995518951F1ED42A405D0E51C909D27E3B3C5A4
https://storage.googleapis.com/download.tensorflow.org/data/bbc-text.csv
原表 SHA256 FDAEE0F7451CD8DB2709D00E992886FE1C387EE332B8C7B7C1554ED3D3E3382E
已附实际使用的划分。如要从原始 BBC 表复现去重与分层，可在副本中运行 python news.py bbc-text.csv 代替 python news.py。
