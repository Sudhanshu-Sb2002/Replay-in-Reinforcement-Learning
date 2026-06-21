from agents_solutions import *


def run_pre_training(exp_params: dict, environment: Environment, agent: RLagent):
    """
    Simply runs the RL experiment as specified by the parameters.
    :param exp_params: further parameters of the experiment
    :param environment: the environment we're using
    :param agent: the agent we're using
    :return: a list containing the reward rates and a
    """
    # Running the experiment ###########################################################################################
    for step in range(exp_params['pre_training_steps']):
        # 1) Check to see what we can do and pick an action to follow
        action = agent.action_selection()
        action = action['action']

        # 2) Take the step
        transition = environment.take_action(action=action)

        # 3) ... and learn from it
        agent.pre_train(action=action, arrival_state=transition['state'], reward=0)
    init_state = environment.reset()
    agent.move(init_state)
    return


def run_experiment(exp_params: dict, environment: Environment, agent: RLagent, replay_threshold=None,replay_criteria=None) -> dict:
    """
    Simply runs the RL experiment as specified by the parameters.
    :param exp_params: further parameters of the experiment
    :param environment: the environment we're using
    :param agent: the agent we're using
    :param replay_threshold: the threshold for replay
    :return: a list containing the reward rates and a
    """
    if replay_criteria is None:
        replay_criteria = 'deltaQ'
    # Running the experiment ###########################################################################################
    reward_rate = np.zeros( exp_params['nr_of_episodes'])
    costs= np.zeros(( exp_params['nr_of_episodes'],3))
    for episode_idx in range(exp_params['nr_of_episodes']):
        terminated = False
        nr_of_steps = 0

        if exp_params['obstruct_corridor'] is not None and exp_params['obstruct_corridor'] == episode_idx:
            environment.obstruct()

        while not terminated:
            # 1) Check to see what we can do and pick an action to follow
            if agent._action_selection_stratergy == 'softmax' and agent._dual_beta:  # pick beta=beta/4
                action = agent.action_selection(beta=agent._beta *4)
            else:
                action = agent.action_selection()
            action = action['action']

            # 2) Take the step
            transition = environment.take_action(action=action)
            terminated = transition['terminated']

            # 3) ... and learn from it
            delta_Q = agent.reinforcement_learning(action=action, arrival_state=transition['state'],
                                                   reward=transition['reward'], terminated=terminated)

            if ((replay_criteria=='deltaQ' and replay_threshold is not None and abs(delta_Q) > replay_threshold)
                    or (replay_criteria=='reward' and transition['reward'] > 0)):
                agent.memory_replay()

            nr_of_steps += 1
        reward_rate[episode_idx] = transition['reward'] / nr_of_steps
        costs[episode_idx]=np.array([agent._physical_steps,agent._mental_value_iteration,agent._mental_replay_steps])
    return reward_rate, costs
