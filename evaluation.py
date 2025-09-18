import torch
from main import online_network_car
import gym

completados=0
env_car = gym.make("MountainCar-v0", render_mode="human") 
for episode in range(100):

    state,info=env_car.reset()
    done=False
    step=0


    while not done:

        with torch.no_grad():
            step+=1
            q_values=online_network_car(torch.tensor(state))
            action = torch.argmax(q_values).item()
            next_state,reward,terminate,truncated,_=env_car.step(action)
            done=terminate or truncated
        state=next_state

       
        if done and state[0]>=0.5:
            completados+=1
            print(f"Episodio {episode+1},step:{step} completado--- completados: {completados}")