"""
good_functions.py
只包含 d2l 库里没有、但教材中需要手写的函数。

用法:
    from good_functions import *
"""

import torch
from torch import nn
from IPython import display
from d2l import torch as d2l


def data_iter(batch_size, features, labels):
    """手动批量数据迭代器（d2l 没有）

    参数:
        batch_size (int):        每批样本数
        features (torch.Tensor):  特征矩阵
        labels (torch.Tensor):    标签向量

    生成:
        (X_batch, y_batch): 每次产出一批数据
    """
    import random
    num_examples = len(features)
    indices = list(range(num_examples))
    random.shuffle(indices)
    for i in range(0, num_examples, batch_size):
        batch_indices = torch.tensor(indices[i:min(i + batch_size, num_examples)])
        yield features[batch_indices], labels[batch_indices]


def softmax(X):
    """对矩阵 X 每行做 softmax（d2l 没有）

    参数:
        X (torch.Tensor): 形状 (batch_size, num_classes)，任意实数

    返回:
        torch.Tensor: 同形状，每行和为 1（概率分布）
    """
    X_exp = torch.exp(X)
    partition = X_exp.sum(1, keepdim=True)
    return X_exp / partition


def cross_entropy(y_hat, y):
    """交叉熵损失（d2l 没有，d2l 的 nn.CrossEntropyLoss 内部自带 softmax）

    参数:
        y_hat (torch.Tensor): 预测概率，形状 (batch_size, num_classes)
        y (torch.Tensor):      真实标签，形状 (batch_size,)，值为类别索引

    返回:
        torch.Tensor: 每个样本的损失值（向量）
    """
    return -torch.log(y_hat[range(len(y_hat)), y])


def evaluate_accuracy(net, data_iter):
    """计算模型在数据集上的平均准确率（d2l 没有）

    参数:
        net:       模型（函数或 nn.Module）
        data_iter: 数据迭代器

    返回:
        float: 平均准确率（0~1）
    """
    if isinstance(net, torch.nn.Module):
        net.eval()
    metric = d2l.Accumulator(2)
    with torch.no_grad():
        for X, y in data_iter:
            metric.add(d2l.accuracy(net(X), y), y.numel())
    return metric[0] / metric[1]


def train_epoch_ch3(net, train_iter, loss, updater):
    """训练一个 epoch（d2l 没有）

    参数:
        net:        模型（函数或 nn.Module）
        train_iter: 训练集数据迭代器
        loss:       损失函数
        updater:     参数更新器（函数 或 torch.optim.Optimizer）

    返回:
        (float, float): (平均损失, 平均准确率)
    """
    if isinstance(net, torch.nn.Module):
        net.train()
    metric = d2l.Accumulator(3)
    for X, y in train_iter:
        y_hat = net(X)
        l = loss(y_hat, y)
        if isinstance(updater, torch.optim.Optimizer):
            updater.zero_grad()
            l.mean().backward()
            updater.step()
        else:
            l.sum().backward()
            updater(X.shape[0])
        # 兼容两种损失函数：
        #   nn.CrossEntropyLoss() 返回标量均值 → 需乘 batch_size 还原为总损失
        #   手写 cross_entropy 返回向量 → l.sum() 就是总损失
        batch_loss = l.sum().item() * y.numel() if l.dim() == 0 else l.sum().item()
        metric.add(batch_loss, d2l.accuracy(y_hat, y), y.numel())
    return metric[0] / metric[2], metric[1] / metric[2]


def _init_plot(num_epochs):
    """创建三合一实时绘图，返回 (fig, axes, lines)"""
    import matplotlib.pyplot as plt
    from IPython import get_ipython

    ipython = get_ipython()
    if ipython is not None:
        ipython.run_line_magic('config', 'InlineBackend.figure_format = "png"')

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    labels = ['train loss', 'train acc', 'test acc']
    lines = []
    for ax, lbl in zip(axes, labels):
        line, = ax.plot([], [], label=lbl)
        lines.append(line)
        ax.set_xlabel('epoch')
        ax.set_ylabel(lbl)
        ax.legend(loc='best')
        ax.set_xlim(1, num_epochs)
    fig.tight_layout()
    return fig, axes, lines


def _update_plot(fig, axes, lines, data, epoch, num_epochs):
    """更新绘图数据并刷新"""
    from IPython import display
    for i, (line, d) in enumerate(zip(lines, data)):
        line.set_data(range(1, len(d) + 1), d)
        if d:
            ymin, ymax = min(d), max(d)
            pad = (ymax - ymin) * 0.1 or 0.1
            axes[i].set_ylim(ymin - pad, ymax + pad)
        axes[i].set_title(f'{line.get_label()}  (epoch {epoch+1}/{num_epochs})')
    display.clear_output(wait=True)
    display.display(fig)


def train_ch3(net, train_iter, test_iter, loss, num_epochs, updater):
    """CPU 训练，调用方式不变"""
    if isinstance(net, torch.nn.Module):
        net.train()
    fig, axes, lines = _init_plot(num_epochs)
    data = [[], [], []]

    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch_ch3(net, train_iter, loss, updater)
        test_acc = evaluate_accuracy(net, test_iter)
        data[0].append(train_loss)
        data[1].append(train_acc)
        data[2].append(test_acc)

    # 一次性绘制最终三张图（避免每 epoch 实时刷新在 Jupyter 里卡住）
    for i, (line, d) in enumerate(zip(lines, data)):
        line.set_data(range(1, len(d) + 1), d)
        if d:
            ymin, ymax = min(d), max(d)
            axes[i].set_ylim(ymin - (ymax - ymin) * 0.1, ymax + (ymax - ymin) * 0.1)
    display.clear_output(wait=True)
    display.display(fig)
    print(f'done — loss {train_loss:.4f}, train acc {train_acc:.4f}, test acc {test_acc:.4f}')
    return train_loss, train_acc


def train_ch3_gpu(net, train_iter, test_iter, loss, num_epochs, updater):
    """GPU 训练：自动把数据一次性预加载到 GPU，避免每个 batch 重复传输"""
    from IPython import display
    device = torch.device('cuda')
    net = net.to(device)
    # 若优化器是在模型搬到 GPU 前创建的，其绑定的参数仍是 CPU 版，
    # 直接用它会报 device 不一致 → 按模型现存超参重建优化器
    if isinstance(updater, torch.optim.Optimizer):
        hyper = {k: v for k, v in updater.param_groups[0].items() if k != 'params'}
        updater = type(updater)(net.parameters(), **hyper)

    # 预加载全部数据到 GPU
    X_train, y_train = [], []
    for X, y in train_iter:
        X_train.append(X.to(device))
        y_train.append(y.to(device))
    X_train, y_train = torch.cat(X_train), torch.cat(y_train)

    X_test, y_test = [], []
    for X, y in test_iter:
        X_test.append(X.to(device))
        y_test.append(y.to(device))
    X_test, y_test = torch.cat(X_test), torch.cat(y_test)
    batch_size = next(iter(train_iter))[0].shape[0]

    if isinstance(net, torch.nn.Module):
        net.train()
    fig, axes, lines = _init_plot(num_epochs)
    data = [[], [], []]
    n = len(X_train)

    for epoch in range(num_epochs):
        perm = torch.randperm(n, device=device)
        total_loss, correct, count = 0.0, 0, 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            y_hat = net(X_train[idx])
            l = loss(y_hat, y_train[idx])
            updater.zero_grad()
            l.backward()
            updater.step()
            total_loss += l.item() * y_train[idx].numel()
            correct += (y_hat.argmax(1) == y_train[idx]).sum().item()
            count += y_train[idx].numel()

        train_loss, train_acc = total_loss / count, correct / count
        net.eval()
        with torch.no_grad():
            test_acc = (net(X_test).argmax(1) == y_test).float().mean().item()
        net.train()

        data[0].append(train_loss)
        data[1].append(train_acc)
        data[2].append(test_acc)

    # 一次性绘制最终三张图（避免每 epoch 实时刷新在 Jupyter 里卡住）
    for i, (line, d) in enumerate(zip(lines, data)):
        line.set_data(range(1, len(d) + 1), d)
        if d:
            ymin, ymax = min(d), max(d)
            axes[i].set_ylim(ymin - (ymax - ymin) * 0.1, ymax + (ymax - ymin) * 0.1)
    display.clear_output(wait=True)
    display.display(fig)
    print(f'done — loss {train_loss:.4f}, train acc {train_acc:.4f}, test acc {test_acc:.4f}')
    return train_loss, train_acc



class DropoutMLP(torch.nn.Module):
    """普适的带丢弃法的多层感知机（替代文件19里写死的 Net 类）。

    相比写死的版本，它：
      - 支持任意数量的隐藏层（hidden_dims 传列表）
      - 每个隐藏层可单独设定丢弃率
      - 用 nn.Dropout，自带 .train()/.eval() 切换，不用手动判断 training

    参数:
        num_inputs (int):          输入维度（如图片展平后的 784）
        num_outputs (int):         输出维度（如 10 分类）
        hidden_dims (int | list):  各隐藏层单元数；传 int 则单隐藏层，传列表则多层
        dropout_rate (float|list): 各隐藏层丢弃率；传列表时长须等于隐藏层数，传 float 则所有隐藏层相同

    示例:
        net = DropoutMLP(784, 10, hidden_dims=[256, 256], dropout_rate=[0.2, 0.5])
        train_ch3(net, train_iter, test_iter, loss, num_epochs, updater)
    """
    def __init__(self, num_inputs, num_outputs, hidden_dims, dropout_rate=0.5):
        super().__init__()
        if isinstance(hidden_dims, int):
            hidden_dims = [hidden_dims]
        if isinstance(dropout_rate, (int, float)):
            dropout_rate = [float(dropout_rate)] * len(hidden_dims)
        assert len(dropout_rate) == len(hidden_dims), \
            'dropout_rate 须与隐藏层数一致（或传单个 float 表示所有层相同）'

        # 组装成 [线性→ReLU→Dropout] × 隐藏层数 + 最后输出线性层
        self.layers = torch.nn.ModuleList()
        dims = [num_inputs] + list(hidden_dims)
        for i in range(len(hidden_dims)):
            self.layers.append(torch.nn.Linear(dims[i], dims[i + 1]))
            self.layers.append(torch.nn.ReLU())
            self.layers.append(torch.nn.Dropout(dropout_rate[i]))
        self.layers.append(torch.nn.Linear(hidden_dims[-1], num_outputs))

    def forward(self, X):
        # 自动展平任意维输入（批量,通道,高,宽）→（批量,特征），MLP 只需向量
        X = X.reshape(X.shape[0], -1)
        for layer in self.layers:
            X = layer(X)
        return X


def train_ch6_plus(net, train_iter, test_iter, num_epochs, lr, device,
                   preload=False, plot=True, verbose=True,
                   save_best=True):
    """GPU 训练（第 6 章）：教材 train_ch6 的增强版，训练逻辑与教材完全一致。

    解决教材 train_ch6 的三个痛点：
      1. Animator 实时动画会清掉/遮挡 print 文本
         → 改为每个 epoch 打印一行，结束后画一张静态汇总图
      2. 函数不返回任何结果，曲线数据无法复用（做对比实验不方便）
         → 返回 history 字典（含完整曲线和最终指标）
      3. 每个 batch 都做一次 CPU→GPU 传输，数据搬运拖慢训练
         → preload=True 可把整集数据一次性预加载到 GPU
           （224×224 的数据集会占几 GB 显存，默认关闭；96×96 可开）

    参数:
        net (nn.Module):         模型
        train_iter / test_iter:  数据迭代器
        num_epochs (int):        训练轮数
        lr (float):              学习率
        device (torch.device):   目标设备（d2l.try_gpu()）
        preload (bool):          整集数据预加载到 GPU（数据集小/显存足时开）
        plot (bool):             结束后是否画静态汇总图
        verbose (bool):          是否逐 epoch 打印

    返回:
        dict: {'train_loss': [...], 'train_acc': [...], 'test_acc': [...],
               'examples_per_sec': float, 'best_test_acc': float,
               'best_epoch': int}
    """
    from IPython import display

    def init_weights(m):
        if type(m) == nn.Linear or type(m) == nn.Conv2d:
            nn.init.xavier_uniform_(m.weight)
    net.apply(init_weights)
    print('training on', device)
    net.to(device)
    # 优化器在 to(device) 之后创建，保证参数与优化器在同一设备
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    loss = nn.CrossEntropyLoss()
    num_batches = len(train_iter)

    history = {'train_loss': [], 'train_acc': [], 'test_acc': []}
    # 最优模型检查点：test acc 创新高时保存当轮权重副本（存 CPU，不占显存）
    best_acc, best_epoch, best_state = -1.0, 0, None

    if preload:
        # ---- 预加载路径：整集数据一次性搬上 GPU，之后不再做 CPU→GPU 传输 ----
        Xs, ys = [], []
        bs = None
        for X, y in train_iter:
            bs = X.shape[0] if bs is None else bs
            Xs.append(X.to(device)); ys.append(y.to(device))
        Xs, ys = torch.cat(Xs), torch.cat(ys)
        Xt, yt = [], []
        for X, y in test_iter:
            Xt.append(X.to(device)); yt.append(y.to(device))
        Xt, yt = torch.cat(Xt), torch.cat(yt)
        n = len(ys)
        timer = d2l.Timer()

        for epoch in range(num_epochs):
            perm = torch.randperm(n, device=device)   # 等效于 shuffle=True
            metric = d2l.Accumulator(3)
            net.train()
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                X, y = Xs[idx], ys[idx]
                optimizer.zero_grad()
                y_hat = net(X)
                l = loss(y_hat, y)
                l.backward()
                optimizer.step()
                with torch.no_grad():
                    metric.add(l * y.numel(), d2l.accuracy(y_hat, y), y.numel())
            train_l = metric[0] / metric[2]
            train_acc = metric[1] / metric[2]
            net.eval()
            with torch.no_grad():
                test_acc = (net(Xt).argmax(1) == yt).float().mean().item()
                if test_acc > best_acc:
                    best_acc, best_epoch = test_acc, epoch + 1
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            net.train()
            history['train_loss'].append(train_l)
            history['train_acc'].append(train_acc)
            history['test_acc'].append(test_acc)
            if verbose:
                print(f'epoch {epoch+1:2d}/{num_epochs}: loss {train_l:.3f} | '
                      f'train acc {train_acc:.3f} | test acc {test_acc:.3f}', flush=True)
        examples_per_sec = metric[2] * num_epochs / max(timer.sum(), 1e-6)
    else:
        # ---- 常规路径：与教材 train_ch6 完全一致，只是不画实时动画 ----
        timer = d2l.Timer()
        for epoch in range(num_epochs):
            metric = d2l.Accumulator(3)
            net.train()
            for X, y in train_iter:
                optimizer.zero_grad()
                X, y = X.to(device), y.to(device)
                y_hat = net(X)
                l = loss(y_hat, y)
                l.backward()
                optimizer.step()
                with torch.no_grad():
                    metric.add(l * X.shape[0], d2l.accuracy(y_hat, y), X.shape[0])
            train_l = metric[0] / metric[2]
            train_acc = metric[1] / metric[2]
            test_acc = d2l.evaluate_accuracy_gpu(net, test_iter)
            if test_acc > best_acc:
                best_acc, best_epoch = test_acc, epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            history['train_loss'].append(train_l)
            history['train_acc'].append(train_acc)
            history['test_acc'].append(test_acc)
            if verbose:
                print(f'epoch {epoch+1:2d}/{num_epochs}: loss {train_l:.3f} | '
                      f'train acc {train_acc:.3f} | test acc {test_acc:.3f}', flush=True)
        examples_per_sec = metric[2] * num_epochs / max(timer.sum(), 1e-6)

    history['examples_per_sec'] = examples_per_sec
    if save_best and best_state is not None:
        net.load_state_dict(best_state)
        history['best_test_acc'] = best_acc
        history['best_epoch'] = best_epoch
        print(f'已载回 test acc 最高的权重：epoch {best_epoch}，test acc {best_acc:.3f}'
              f'（此后 net 即最优模型，可直接用于推理）')
    print(f'最终: loss {train_l:.3f}, train acc {train_acc:.3f}, test acc {test_acc:.3f}')
    # 计时器精度保护：极小数据集跑得太快时测不出吞吐量，不显示荒谬数字
    if timer.sum() > 0.01:
        print(f'{examples_per_sec:.1f} examples/sec on {str(device)}')

    if plot:
        # 全部打印完之后，才画一张静态汇总图
        # 注意：不能用 clear_output——它会把上面打印的关键数据全部清掉
        d2l.plot(list(range(1, num_epochs + 1)),
                 [history['train_loss'], history['train_acc'], history['test_acc']],
                 xlabel='epoch',
                 legend=['train loss', 'train acc', 'test acc'],
                 figsize=(6, 4))
        fig = d2l.plt.gcf()
        display.display(fig)
        d2l.plt.close(fig)   # 防 inline backend 在 cell 结束时重复显示同一张图
    return history
