triton_dist.language 接口
=========================

本模块为运行在昇腾 NPU 上的 Triton kernel 提供分布式计算原语，支持分布式系统中多个处理单元间的通信与同步。

所有 API 可通过 ``triton_dist.language`` 或简写 ``tdl`` 访问：

.. code-block:: python

   import triton_dist.language as tdl

关于原始 Triton-distributed 项目的更多背景信息，请参考 `triton-distributed 文档 <https://triton-distributed.readthedocs.io>`_。

分布式操作
----------

.. py:function:: wait(barrierPtrs, numBarriers, scope: str, semantic: str, waitValue: int = 1) -> tensor

   等待屏障指针直到满足指定条件。

   :param barrierPtrs: 指向内存中屏障位置的标量指针
   :param numBarriers: 需要等待的屏障数量
   :param scope: 内存作用域。当前 Ascend 仅支持作用域 ``"sys"``，scope 参数的其他取值会被自动提升为 ``"sys"``
   :param semantic: 内存语义/顺序：``"acquire"``、``"release"``、``"acq_rel"`` 或 ``"relaxed"``
   :param waitValue: 在屏障位置等待的值（默认：1）
   :returns: int32 同步 token。可将其作为 ``consume_token`` 的第二个参数，以建立 wait 与后续数据访问之间的依赖关系

   示例：

   .. code-block:: python

      # 使用 acquire 语义等待屏障
      token = tdl.wait(barrier_ptr, numBarriers=1, scope="sys", semantic="acquire", waitValue=1)
      data_ptr = tdl.consume_token(data_ptr, token)
      data = tl.load(data_ptr)

.. py:function:: consume_token(value, token) -> tensor or tensor_descriptor

   消费一个 token 并将其与值关联，建立顺序依赖关系。

   :param value: 要与 token 关联的张量或张量描述符
   :param token: ``wait`` 返回的整数同步 token
   :returns: 附加了 token 依赖的输入值（类型与输入相同）

   此操作用于在分布式流水线中建立顺序约束。返回值保持与输入相同的形状和类型。

.. py:function:: rank(axis: int = -1) -> tensor

   获取当前处理单元的 rank（ID）。

   :param axis: 为 device mesh 支持预留，此参数会被忽略并返回全局 rank。
   :returns: 包含当前 rank 的 int32 张量

   示例：

   .. code-block:: python

      my_rank = tdl.rank()  # 获取全局 rank

.. py:function:: num_ranks(axis: int = -1) -> tensor

   获取系统中的总 rank 数（处理单元数）。

   :param axis: 为 device mesh 支持预留，此参数会被忽略并返回总 rank 数。
   :returns: 包含总 rank 数的 int32 张量

   示例：

   .. code-block:: python

      total_ranks = tdl.num_ranks()  # 获取总 rank 数

.. py:function:: symm_at(ptr, rank) -> tensor

   获取指定远程 rank 上指针的对称地址。

   :param ptr: 指向单个对称内存地址的标量指针（必须是标量指针，而非块指针）
   :param rank: 要获取其对称地址的目标 rank
   :returns: 包含指定 rank 上对称指针的张量（类型与输入指针相同）

   仅支持标量指针。要求内存在所有 rank 上被分配为对称内存。

   示例：

   .. code-block:: python

      # 获取 rank 1 上的对称地址
      remote_ptr = tdl.symm_at(local_ptr, rank=1)

.. py:function:: notify(ptr, rank, signal: int = 1, sig_op: str = "set", comm_scope: str = "inter_node") -> tensor

   通过更新远程内存位置向远程 rank 发送通知信号。

   :param ptr: 指向信号位置的标量指针（必须是标量指针）
   :param rank: 要通知的目标 rank
   :param signal: 要发送的信号值（默认：1）
   :param sig_op: 信号操作类型（默认：``"set"``）
   :param comm_scope: 通信作用域。当前 Ascend 忽略该参数；实际路径由 ACLSHMEM 根据目标 rank 及运行时拓扑自动选择。
   :returns: 空张量（操作有副作用但无返回值）

   **信号操作：**

   - ``"set"`` -- 设置目标位置的值
   - ``"add"`` -- 将值加到目标位置

   .. warning::

      int32 信号的 ADD 操作在 Vector 上执行。在 Cube/Vector 混合内核中，即使源码中 ADD 位于 dot 之后，对端也可能在 Cube 仍在读取当前分块时观察到计数更新。如果对端根据信号复用分块缓冲区，请在执行 ADD 前显式同步 Cube 和 Vector。例如，若以 Cube 写回输出作为分块完成的标志，请在 Cube 写回后执行 ``sync_block_set``，在 Vector 执行 ADD 前执行配对的 ``sync_block_wait``（从 Cube 的 ``PIPE_FIX`` 到 Vector 的 ``PIPE_S``）。

   **通信作用域：**

   - ``"intra_node"`` -- 单节点内
   - ``"inter_node"`` -- 跨节点

   **平台特定要求（昇腾）：**

   - 信号指针必须是 ``int32``、``int64`` 或 ``uint64`` 类型
   - 对于 ``int64``/``uint64`` 类型，仅支持 ``sig_op="set"``
   - 对于 ``int32`` 类型，支持 ``"set"`` 和 ``"add"`` 两种操作

   示例：

   .. code-block:: python

      # 通过设置信号为 1 通知 rank 1
      tdl.notify(signal_ptr, rank=1, signal=1, sig_op="set", comm_scope="inter_node")

      # 通过递增信号通知 rank 2
      tdl.notify(signal_ptr, rank=2, signal=1, sig_op="add", comm_scope="intra_node")

外部库调用
----------

.. py:function:: extern_call(lib_name: str, lib_path: str, args: list, arg_type_symbol_dict: dict, is_pure: bool) -> tensor

   在 Triton kernel 内部调用外部库函数。

   :param lib_name: 外部库名称
   :param lib_path: 库的文件系统路径
   :param args: 传递给函数的参数列表
   :param arg_type_symbol_dict: 将参数类型元组映射到 (函数名, 返回类型) 对的字典
   :param is_pure: 函数是否为纯函数（无副作用）
   :returns: 包含外部函数返回值的张量

   所有参数必须是标量类型（不支持块/张量参数）。函数根据参数类型分发到相应的外部符号。此功能在设备端 SHMEM 操作中内部使用。

   示例：

   .. code-block:: python

      result = tdl.extern_call(
          "libshmem_device",
          "",
          [ptr, value, pe],
          {
              (tl.pointer_type(tl.int32), tl.int32, tl.int32): ("aclshmem_int32_p", ()),
          },
          is_pure=False
      )

注意事项
--------

内存顺序与同步
^^^^^^^^^^^^^^

本模块的分布式操作会与硬件内存层次结构及互连产生交互。使用屏障操作、等待原语和通知时：

- 根据内存一致性需求选择适当的 ``semantic`` 参数
- 需要观察其他线程的写操作时使用 ``acquire`` 语义
- 向其他线程发布数据时使用 ``release`` 语义

对称内存
^^^^^^^^

若干操作（``symm_at``、``notify``）需要对称内存——在每个 rank 的地址空间中以相同偏移量分配的内存。确保使用对称分配原语分配内存（参见 :doc:`shmem_host`）。

平台支持
^^^^^^^^

这些 API 专为昇腾 NPU 设计。如各 API 描述中所述，某些操作具有昇腾特定的行为或约束。
