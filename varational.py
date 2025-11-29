import torch
import torch.nn as nn
from typing import Optional, Callable, Literal

class ThreeDVar:
    def __init__(
        self,
        background_covariance: torch.Tensor, # B 矩阵
        R: torch.Tensor,                     # R 矩阵
        state_dim: int,
        initial_state: Optional[torch.Tensor] = None,
        device: str = "cuda"
    ):
        """     
          background_covariance (B): 背景误差协方差矩阵 [p, p]
          R: 观测误差协方差矩阵 [p, p]
          state_dim: 状态维度 p
          initial_state: 初始状态向量 [p]
          device: 计算设备 ('cpu' 或 'cuda')
        """
        self.p = state_dim
        self.device = torch.device(device)
        
        # 1. 存储矩阵并确保存储在正确的设备上
        self.B = background_covariance.to(self.device)
        self.R = R.to(self.device)
        
        # 2. 初始化状态
        if initial_state is not None:
            self.state = initial_state.to(self.device)
        else:
            self.state = torch.zeros(self.p, device=self.device)

        # 3. 预计算 (Pre-computation) - 提升效率的关键
        # 在 3D-Var 中，B 和 R 通常是静态的，因此我们可以预先算好逆矩阵和增益
        print("Initializing 3D-Var matrices...")
        
        # 防止矩阵奇异的微小扰动
        jitter = 1e-6 * torch.eye(self.p, device=self.device)
        
        # 计算 B_inv and R_inv (用于变分模式)
        self.B_inv = torch.linalg.solve(self.B + jitter, torch.eye(self.p, device=self.device))
        self.R_inv = torch.linalg.solve(self.R + jitter, torch.eye(self.p, device=self.device))
        
        # 计算 Kalman Gain K (用于解析模式)
        # K = B * (B + R)^-1
        S = self.B + self.R + jitter
        # solve: K @ S = B  -> S.T @ K.T = B.T -> S @ K.T = B
        self.K = torch.linalg.solve(S, self.B).T
        print("Initialization complete.")

    def forecast_step(self, model: Callable[[torch.Tensor], torch.Tensor]) -> None:
        """
        预测步骤: x_b = M(x_a)
        """
        # 确保不需要梯度计算，节省显存
        with torch.no_grad():
            self.state = model(self.state)

    def analysis_step(
        self,
        observations: torch.Tensor,
        mode: Literal['analytic', 'variational'] = 'analytic',
        # 以下参数仅用于 'variational' 模式
        lr: float = 1e-2,
        max_iter: int = 50,
        verbose: bool = False
    ) -> torch.Tensor:
        """
        同化分析步骤
        
        Args:
            observations: 观测向量 y [p]
            mode: 
                - 'analytic': 使用公式直接计算
                - 'variational': 使用梯度下降最小化 J(x)
        """
        y = observations.to(self.device)
        
        if mode == 'analytic':
            return self._analysis_analytic(y)
        elif mode == 'variational':
            return self._analysis_variational(y, lr, max_iter, verbose)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def _analysis_analytic(self, y: torch.Tensor) -> torch.Tensor:
        """解析解: x_a = x_b + K(y - x_b)"""
        with torch.no_grad():
            # 创新向量
            innovation = y - self.state
            # 更新
            increment = self.K @ innovation
            self.state = self.state + increment
        return self.state

    def _analysis_variational(
        self, 
        y: torch.Tensor, 
        lr: float, 
        max_iter: int, 
        verbose: bool
    ) -> torch.Tensor:
        """变分求解: Minimize J(x)"""
        # x_b 是当前的先验状态 (不可变)
        x_b = self.state.clone().detach()
        
        # x 是我们要优化的后验状态 (可变)
        x = x_b.clone().detach()
        x.requires_grad_(True)
        
        # 使用 SGD 或 Adam
        optimizer = torch.optim.SGD([x], lr=lr, momentum=0.9)
        # optimizer = torch.optim.Adam([x], lr=lr) # Adam 通常更稳健
        
        for it in range(max_iter):
            optimizer.zero_grad()
            
            # --- 计算代价函数 J ---
            # 1. Background term: 0.5 * (x - x_b)^T B^-1 (x - x_b)
            dx = x - x_b
            J_b = 0.5 * dx @ (self.B_inv @ dx)
            
            # 2. Observation term: 0.5 * (x - y)^T R^-1 (x - y)
            # 这里假设 H=I，即 H(x) = x
            dy = x - y
            J_o = 0.5 * dy @ (self.R_inv @ dy)
            
            J = J_b + J_o
            
            if verbose and (it % 10 == 0 or it == max_iter - 1):
                print(f"Iter {it:3d} | J={J.item():.4e} (Jb={J_b.item():.2e}, Jo={J_o.item():.2e})")
            
            J.backward()
            optimizer.step()
        
        # 更新类内部状态
        self.state = x.detach()
        return self.state