from src import Agent, ChipletEnvironment, ReplayBuffer


if __name__ == "__main__":

    env = ChipletEnvironment(
        case="./sys_micro150.cfg",
        wire_mask_scale=1.0,
        reward_scale=1.0,
        num_macros_to_place=10,
        grid=10
    )
    state = env.reset()
    print(state.shape)
    print(state)