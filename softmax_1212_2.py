# softmax_np.py v2
# 自编Softmax回归：AdamW优化器 + 动量 + 自适应学习率 + 解耦L2 + 梯度裁剪 + 余弦退火
# 针对问题：稀疏TF-IDF下稀有特征梯度弱、L2压制稀有特征、固定lr收敛慢
import numpy as np


class AdamW:
    """自实现AdamW：一阶矩(动量)+二阶矩(自适应)+解耦权重衰减"""
    def __init__(self, lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = {}
        self.v = {}
        self.t = 0
        self._scheduler = lambda step: lr

    def set_scheduler(self, fn):
        self._scheduler = fn

    def step(self, params, grads):
        self.t += 1
        lr = self._scheduler(self.t)
        for k in params:
            g = grads[k]
            # 解耦权重衰减：L2独立作用于参数，不进梯度
            params[k] -= lr * self.weight_decay * params[k]
            # 一阶矩（动量）
            self.m.setdefault(k, np.zeros_like(g))
            self.v.setdefault(k, np.zeros_like(g))
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            # 二阶矩（自适应）
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * (g * g)
            # 偏差修正
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)
            # 自适应更新：稀有特征v小→有效lr大
            params[k] -= lr * m_hat / (np.sqrt(v_hat) + self.eps)


class SoftmaxRegression:
    def __init__(self, n_classes, lr=3e-3, epochs=300, batch_size=256,
                 weight_decay=0.01, grad_clip=1.0, warmup_ratio=0.1,
                 random_state=42):
        self.n_classes = n_classes
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.grad_clip = grad_clip
        self.warmup_ratio = warmup_ratio
        self.rng = np.random.default_rng(random_state)
        self.loss_history = []

    def _softmax(self, z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def _clip(self, grads, max_norm):
        total = sum(np.sum(g * g) for g in grads.values())
        total = np.sqrt(total)
        if total > max_norm:
            scale = max_norm / (total + 1e-12)
            for k in grads:
                grads[k] *= scale
        return total

    def fit(self, X, y, sample_weight=None):
        n_samples, n_features = X.shape
        # Xavier初始化：比0.01更合适的初始尺度
        std = np.sqrt(2.0 / (n_features + self.n_classes))
        params = {
            'W': self.rng.normal(0, std, (n_features, self.n_classes)),
            'b': np.zeros(self.n_classes)
        }
        Y = np.zeros((n_samples, self.n_classes))
        Y[np.arange(n_samples), y] = 1

        if sample_weight is None:
            sample_weight = np.ones(n_samples)
        sample_weight = sample_weight / sample_weight.sum() * n_samples

        optimizer = AdamW(lr=self.lr, weight_decay=self.weight_decay)

        # 线性warmup + 余弦退火
        steps_per_epoch = (n_samples + self.batch_size - 1) // self.batch_size
        total_steps = self.epochs * steps_per_epoch
        warmup_steps = int(self.warmup_ratio * total_steps)

        def sched(step):
            if step < warmup_steps:
                return self.lr * step / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return self.lr * 0.5 * (1 + np.cos(np.pi * progress))

        optimizer.set_scheduler(sched)

        for epoch in range(self.epochs):
            idx = self.rng.permutation(n_samples)
            epoch_loss = 0.0
            for start in range(0, n_samples, self.batch_size):
                bi = idx[start:start + self.batch_size]
                Xb = X[bi].toarray() if hasattr(X[bi], 'toarray') else X[bi]
                Yb = Y[bi]
                wb = sample_weight[bi]

                z = Xb @ params['W'] + params['b']
                P = self._softmax(z)

                # 报告用loss（含L2仅用于监控，不进梯度）
                ce = -np.sum(wb[:, None] * Yb * np.log(P + 1e-12)) / len(bi)
                epoch_loss += ce * len(bi)

                # 梯度只用交叉熵，L2由AdamW解耦处理
                diff = (P - Yb) * wb[:, None]
                grads = {
                    'W': Xb.T @ diff / len(bi),
                    'b': diff.sum(axis=0) / len(bi)
                }
                self._clip(grads, self.grad_clip)
                optimizer.step(params, grads)

            self.loss_history.append(epoch_loss / n_samples)
            if (epoch + 1) % 30 == 0:
                print(f'  epoch {epoch+1}/{self.epochs}, ce_loss={self.loss_history[-1]:.4f}')

        self.W = params['W']
        self.b = params['b']
        return self

    def predict_proba(self, X):
        Xd = X.toarray() if hasattr(X, 'toarray') else X
        return self._softmax(Xd @ self.W + self.b)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)