import numpy as np

class Road:
    def __init__(self, stopsigns, cars, n = 2):
        self.roadData = [0] * n
        for i in range(n):
            self.roadData[i] = 0
            
        for i in range(len(stopsigns)):
            self.roadData[i] = 1

        self.cars = cars
        return


class Car:

    def __init__(self, x=0.0, v=0.0, v0=30.0, s0=2.0, T=1.5, 
                 a=0.73, b=1.67, delta=4, length=5.0):
        
        """
        x : vehicle's front bumper position
        v : vehicle's velocity
        v0 : desired velocity (if no traffic)
        s0 : minimum gap to next vehicle (when in traffic)
        T : minimum time to next vehicle
        a : maximum vehicle accleration
        b : target deceleration rate; positive value
        length : vehicle's length

        """
        
        self.x, self.v, self.v0, self.s0 = x, v, v0, s0
        self.T, self.a, self.b = T, a, b
        self.delta, self.length = delta, length

    def idm_accel(self, s, del_v, free):
        
        """
        This acceleration model was inspired by the model presented 
        here: https://en.wikipedia.org/wiki/Intelligent_driver_model.

        s : bumper-to-bumper distance to the next vehicle
        del_v : velocity difference to next vehicle
        free : flag representing if no vehicles in front

        """

        s_star = self.s0 + self.v*self.T + (self.v*del_v)/(2*np.sqrt(self.a*self.b)) if not free else 0
        
        return self.a*(1-(self.v/self.v0)**self.delta-(s_star/s)**2)
        

class Simulation:

    def simulate(t, y, cars):
        n = len(cars)

        xs, vs = y[:,0], y[:,1]

        dxdt = vs
        dvdt = np.zeros(n)
        free = [True if cars[i+1].length - cars[i].length >= 300 else False 
                for i in range(n-1)] # if two vehicles are adequately spaced (300m), treat one behind as free
        free.append(True)  # nth car is leading / free-road
        
        for i in range(n):
            
            if not free[i]: # any car that is not free (assumes nth car is leading)
                s = xs[i+1] - xs[i] - cars[i+1].length
                del_v = vs[i] - vs[i+1] # positive del_v means vehicle is approaching the one in front
            else:
                s, del_v = 1.0, 0.0

            dvdt[i] = cars[i].idm_accel(s, del_v, free[i]) 

        return np.array([dxdt, dvdt])


    def animate():
        pass