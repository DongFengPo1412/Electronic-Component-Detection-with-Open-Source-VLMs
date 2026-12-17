# 三模型架构与推理链
|模型|视觉与语言连接|本项目推理路径与待验误差|
|---|---|---|
|Qwen3-VL-2B-Instruct|视觉 Transformer 经 merger 连到语言模型，DeepStack 向语言层传入多层视觉特征。|R69 使用图像模板和 JSON 坐标，切片坐标映回原图。R103 选用经过 LoRA 的候选生成，再由同模型裁片核验。密集图可能在生成上限处截断。|
|Qwen2-VL-2B-Instruct|动态分辨率、视觉 merger 和多维旋转位置编码。|R69 保留原生 grounding 标记和 0–1000 坐标。R101 多尺度生成候选和同模型核验。量化视觉输入应保持浮点。|
|DeepSeek-VL-1.3B-Chat|本地配置为 SigLIP 384，视觉 token 经 aligner 插入语言模型输入。|R77 使用模板输出 JSON 和 0–1000 坐标后反归一化。S1/S2 分别加载语言 LoRA 与 aligner。核查无框来自语法失败还是定位失败。|

实跑配置入口见 R69 protocol.json、R103 runner 和 R77 run_deepseek_s4_r77.py。架构差异可作为待检验机制。