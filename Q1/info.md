预处理完成！训练集: 9432，验证集: 2359，测试集: 1991


Epoch 151/1000
Epoch [151/1000] Train Loss: 0.0678 | Val Loss: 0.1015 | Val Acc: 96.57%
Epoch 151: Val Loss 未改善 (0.1015)，连续次数: 5/5
触发早停！已在第 151 轮停止训练。


(590hk3) yyff@yangfandeMacBook-Pro-2 hk3 % python3 test.py 
正在从本地加载预处理数据...
Loaded model weights from best_mnist_49_model.pth

--- 测试结果 ---
测试集总数: 1991
分类准确率: 97.04%