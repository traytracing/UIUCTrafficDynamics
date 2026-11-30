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
                 a=0.73, b=1.67, delta=4, length=5.0, p=1, 
                 lc_timer=0.0, lane=0):
        
        """
        x : vehicle's front bumper position
        v : vehicle's velocity
        v0 : desired velocity (if no traffic)
        s0 : minimum gap to next vehicle (when in traffic)
        T : minimum time to next vehicle
        a : maximum vehicle accleration
        b : target deceleration rate; positive value
        length : vehicle's length
        p : politeness factor (<0 -> agressive, 0 -> selfish, 1 -> balanced, >1 -> altruistic)
        lc_timer : lane change cooldown timer
        lane : current lane of vehicle

        Default values provided by the IDM and MOBIL model described below

        """
        
        self.x, self.v, self.v0, self.s0 = x, v, v0, s0
        self.T, self.a, self.b = T, a, b
        self.delta, self.length = delta, length
        self.p, self.lc_timer, self.lane = p, lc_timer, lane

    def idm_accel(self, v, s, del_v, free):
        
        """
        This acceleration model is presented here: 
        https://en.wikipedia.org/wiki/Intelligent_driver_model.

        s : bumper-to-bumper distance to the next vehicle
        del_v : velocity difference to next vehicle
        free : flag representing if no vehicles in front

        """

        s_star = self.s0 + v*self.T + (v*del_v)/(2*np.sqrt(self.a*self.b)) if not free else 0
        
        return self.a*(1-(self.v/self.v0)**self.delta-(s_star/s)**2)
    

class Simulation:

    def simulate(t, y, cars, road_length=None):
        """
        road_length : if given, the road is a ring of this circumference and
                      the front car follows car 0 around the loop.
                      If None, the road is open and the front car is free.
        """
        n = len(cars)

        xs, vs = y[:,0], y[:,1]

        dxdt = vs
        dvdt = np.zeros(n)

        for i in range(n):
            j = (i + 1) % n  # car ahead -> wraps to car 0 on a ring

            if j == 0 and road_length is None:  # open road - front car is free
                s, del_v, free = 1.0, 0.0, True
            else:
                gap = xs[j] - xs[i]
                if road_length is not None:
                    gap %= road_length  # distance ahead measured around ring
                s = gap - cars[j].length  # bumper-to-bumper
                del_v = vs[i] - vs[j]  # positive del_v means vehicle is approaching vehicle in front
                free = s >= 300  # adequately spaced (300m) so treat as free road

            dvdt[i] = cars[i].idm_accel(vs[i], s, del_v, free)

        return np.array([dxdt, dvdt])

    def neighbors(i, lane, xs, lanes, road_length): # closest neighbors to car c in given lane (not necessarily same lane)

        followers, leaders = [], []

        for j in range(len(lanes)):
            if i == j:
                continue

            if lane[j] == lane:

                if road_length is None: # straight road
                    gap = xs[j] - xs[i]

                else: # ring road
                    gap = xs[j] - xs[i] % road_length

                if gap < 0:
                    followers.append([gap, j])
                
                else:
                    leaders.append([gap, j])
                
        return (min(leaders[:,0][1]), max(followers[:,0][1]))
    
    def mobil_lane_change(lanes):

        """
        This model describes when it is safe for a vehicle to change lanes
        based on two criteria: "safety" for drivers in the lane being merged into, and 
        "incentive" to merge to improve one's situation (with a consideration for vehicles
        immediately affected by the merge, too). A politeness factor can be tuned to 
        change the propensity for a car to merge. 

        This model implements the symmetric (US-style) lane-changing rules.

        The full paper outlining this model can be found here: 
        https://www.mtreiber.de/publications/MOBIL_TRB.pdf.
        
        """
        
        # safety criterion


        # incentive criterion