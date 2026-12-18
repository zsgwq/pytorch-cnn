import torch
from torchvision.datasets import FashionMNIST
from torchvision import transforms
import numpy as np
import torch.utils.data as Data
from AlexNet import AlexNet

def test_data_process():
    test_dataset = FashionMNIST(root='./AlexNet/data/', train=False, transform=transforms.Compose([transforms.Resize(size = 227),transforms.ToTensor()]))
    test_loader = Data.DataLoader(dataset=test_dataset,
                                  batch_size=1,
                                  shuffle=True,
                                  num_workers=0
                                  )


    return test_loader

test_loader = test_data_process()

def test_process(model, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model =model.to(device)
    test_acc = 0.0
    test_num = 0

    with torch.no_grad():                                        # 测试时，关闭梯度计算，节省内存
        # 遍历测试集
        for image,labels in test_loader:
            image = image.to(device)
            labels = labels.to(device)
            model.eval()
            # 前向传播 ，获取预测结果
            outputs = model(image)
            # 获取预测结果 ，取最大值的索引 ，作为预测类别
            predicted = torch.argmax(outputs, 1)
            test_acc += torch.sum(predicted == labels.data)
            test_num += image.size(0)
    test_acc = test_acc.double().item() / test_num
    print("test_acc:", test_acc)

     
if __name__ == '__main__':
    model = AlexNet()
    model.load_state_dict(torch.load('E:/pytorch/AlexNet/best_wt_pth/best_wt.pth'))
    test_loader = test_data_process()

    test_process(model, test_loader)

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model =model.to(device)
    # classes = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    # with torch.no_grad():
    #     for image,labels in test_loader:
    #         image = image.to(device)
    #         labels = labels.to(device)
    #         model.eval()
    #         # 前向传播 ，获取预测结果
    #         outputs = model(image)
    #         # 获取预测结果 ，取最大值的索引 ，作为预测类别
    #         predicted = torch.argmax(outputs, 1)
    #         result = predicted.item()
    #         label = labels.item()
    #         print("预测值：", classes[result],"-----------","真实值：",classes[label])
            