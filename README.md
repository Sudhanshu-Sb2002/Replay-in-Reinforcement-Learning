Hippocampal replay mechanisms in the brain are thought to accelerate learning. By storing
experiences and learning from them (offline learning); reward information can be propagated faster -
reducing the number of physical explorations needed. Offline hippocampal reactivations can consist of both pre-play and replay. 

In this report I investigate **bidirectional search**, an algorithm proposed by a recent [paper]{https://hal.science/hal-02504897/file/MBBPreplay2020R3.pdf} to balance
these different types of replays to optimize learning. Bidirectional search consists of
- Prioritized sweeping(backward) – where events which trigger a high Q-value change (surprise) are prioritized in
the replay buffer
- trajectory sampling (forward)-where potential trajectories are explored using the
estimated transition functions. 

Such bidirectional searches are commonly known to
reduce the search space and improve efficiency in graph problems, which is reflected by my benchmarking which compares 
the number of physical and mental computations required for learning

Reference:
- Mehdi Khamassi, Benoît Girard. Modeling awake hippocampal reactivations with model-based
bidirectional search. Biological Cybernetics (Modeling), 2020, 114 (2), pp.231-248.
⟨10.1007/s00422-020-00817-x⟩. ⟨hal-02504897⟩

![image](second_image.png)
![image](main_image.png)