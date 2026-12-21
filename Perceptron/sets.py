import inspect
import random


def create_set(func, set_size: int, X_type:str='int', a:int=0, b:int=100):
    num_params = len(inspect.signature(func).parameters)

    set_X, set_Y = [], []

    for i in range(set_size):
        temp = []
        for j in range(num_params):
            if X_type=='int':
                temp.append(random.randint(a,b))
            elif X_type=='float':
                temp.append(random.random())

        y = func(*temp)
        set_X.append(temp)
        set_Y.append(y)



    return set_X, set_Y