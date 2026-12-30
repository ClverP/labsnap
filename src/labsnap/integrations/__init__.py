"""训练框架集成（可选依赖）。

这里的模块都**不**被 `labsnap` 核心导入：没装 transformers / lightning 的人
`import labsnap` 完全不受影响。只有你显式:

    from labsnap.integrations.hf import LabsnapCallback
    from labsnap.integrations.lightning import LabsnapCallback

才会碰框架。每个集成子模块在框架缺席时也能被 import（基类降级为 object），
这样单元测试不需要装 torch / transformers 也能跑。
"""
