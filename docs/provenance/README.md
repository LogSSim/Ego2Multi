# 来源与校验

从仓库根目录运行 `sha256sum --check SHA256SUMS` 可核对本发布版。`original-engine-digests.txt` 与 `original-hybrid-digests.txt` 记录原 H20 文件指纹。`privacy-edits.json` 给出先前内容调整前后的 SHA-256 以及移出活跃工程的副本数量。[发布版 SHA-256 清单](../../SHA256SUMS)

多份原始训练清单把绝对路径写进了文件内容。路径脱敏会改变这些文件的哈希，历史 `*_ready.json` 仍保留原实验指纹。复验已有权重时应使用原实验的字节一致文件和回执。重新训练时，由新运行生成自己的数据清单、检查点和回执。

发布版重新排列了 `engine/` 中的源码和资产，保留了此次调整前的文件内容。`python -m ego2multi workspace DIRECTORY` 可恢复历史相对路径。[路径映射](../../engine/workspace-layout.json)
