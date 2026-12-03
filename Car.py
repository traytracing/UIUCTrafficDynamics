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

    def idm_accel(self, s, del_v, free):
        
        """
        This acceleration model is presented here: 
        https://en.wikipedia.org/wiki/Intelligent_driver_model.

        v : 
        s : bumper-to-bumper distance to the next vehicle
        del_v : velocity difference to next vehicle
        free : flag representing if no vehicles in front

        """

        s_star = self.s0 + self.v*self.T + (self.v*del_v)/(2*np.sqrt(self.a*self.b)) if not free else 0
        
        return self.a*(1-(self.v/self.v0)**self.delta-(s_star/s)**2)
    

class Simulation:

    def simulate(t, y, cars, lanes, road_length=None):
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
            leader, _ = Simulation.neighbors(i, lanes[i], xs, lanes, road_length)  
            dvdt[i] = Simulation.accel(i, leader, cars, xs, vs, road_length)

        return np.array([dxdt, dvdt])

    def neighbors(i, lane, xs, lanes, road_length): # closest neighbors to car c in given lane (not necessarily same lane)

        leader, follower = -1, -1
        best_ahead, best_behind = np.inf, np.inf

        for j in range(len(lanes)):
            
            if i == j or lanes[j] != lane:
                continue

            if road_length is None: # straight road
                gap = xs[j] - xs[i]
                ahead = gap if gap >= 0 else np.inf
                behind = -gap if gap < 0 else np.inf # need positive distance

            else: # ring road
                 ahead = (xs[j] - xs[i]) % road_length
                 behind = road_length - ahead

            if ahead < best_ahead:
                best_ahead, leader = ahead, j
                
            if behind < best_behind:
                best_behind, follower = behind, j
                
        return leader, follower
    

    def accel(i, j, cars, xs, vs, road_length):

        if i == -1:
            return 0.0 # no follower (result of calls from MOBIL lane change)

        if j == -1: 
            return cars[i].idm_accel(1.0, 0.0, True) # no leader
        
        gap = xs[j] - xs[i]

        if road_length is not None:
            gap %= road_length  # car ahead -> wraps to car 0 on a ring
        
        s = gap - cars[j].length  # bumper-to-bumper
        del_v = vs[i] - vs[j]  # positive del_v means vehicle is approaching vehicle in front
        
        return cars[i].idm_accel(s, del_v, s>=300)


    def bumper_gap(f, l, cars, xs, road_length):  # gap from follower f's front bumper to leader l's rear bumper

        gap = xs[l] - xs[f]

        if road_length is not None:
            gap %= road_length

        return gap - cars[l].length


    def mobil(self, cars, xs, vs, lanes, n_lanes, road_length, rng, dt, b_safe=4.0, 
                          da_th=0.1, cooldown=2.0):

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

        order = rng.permutation(len(cars)) # order to check lane changes; using a random order so that front/back  
                                           # does not get lane change priority everytime

        for i in order: # i is an index representing a car in cars

            if cars[i].lc_timer <= 0:

                same_lane_leader, same_lane_follower = self.neighbors(i, cars[i].lane, xs, lanes, road_length)
                incentive_l, incentive_r = -np.inf, -np.inf

                a_c  = self.accel(i, same_lane_leader, cars, xs, vs, road_length)
                a_o = self.accel(same_lane_follower, i, cars, xs, vs, road_length)
                tilde_a_o = self.accel(same_lane_follower, same_lane_leader, cars, xs, vs, road_length)

                delta_a_o = tilde_a_o - a_o

                # lane change left
                if cars[i].lane > 0:
                    left_lane_leader, left_lane_follower = self.neighbors(i, cars[i].lane-1, xs, lanes, road_length)
                    
                    space = not ((left_lane_leader != -1 and self.bumper_gap(i, left_lane_leader, cars, xs, road_length) <= 0) or
                                 (left_lane_follower != -1 and self.bumper_gap(left_lane_follower, i, cars, xs, road_length) <= 0))

                    if space:
                        a_n_l = self.accel(left_lane_follower, left_lane_leader, cars, xs, vs, road_length)
                        tilde_a_c_l = self.accel(i, left_lane_leader, cars, xs, vs, road_length)
                        tilde_a_n_l = self.accel(left_lane_follower, i, cars, xs, vs, road_length)

                        if tilde_a_n_l >= -b_safe:  # safety criterion
                            incentive_l = (tilde_a_c_l - a_c) + cars[i].p * ((tilde_a_n_l - a_n_l) + delta_a_o)

                # lane change right
                if cars[i].lane < n_lanes - 1:
                    right_lane_leader, right_lane_follower = self.neighbors(i, cars[i].lane+1, xs, lanes, road_length)

                    space = not ((right_lane_leader != -1 and self.bumper_gap(i, right_lane_leader, cars, xs, road_length) <= 0) or
                                 (right_lane_follower != -1 and self.bumper_gap(right_lane_follower, i, cars, xs, road_length) <= 0))
                    
                    if space:
                        a_n_r = self.accel(right_lane_follower, right_lane_leader, cars, xs, vs, road_length)
                        tilde_a_c_r = self.accel(i, right_lane_leader, cars, xs, vs, road_length)
                        tilde_a_n_r = self.accel(right_lane_follower, i, cars, xs, vs, road_length)

                        if tilde_a_n_r >= -b_safe:
                            incentive_r = (tilde_a_c_r - a_c) + cars[i].p * ((tilde_a_n_r - a_n_r) + delta_a_o)


                # incentive criterion
                best = max(incentive_l, incentive_r)

                if best > da_th:
                    # if both criterion satisfied, update state of vehicle immediately (so other
                    # vehicles can see this state)
                    new_lane = cars[i].lane-1 if best == incentive_l else cars[i].lane+1
                    lanes[i] = new_lane
                    cars[i].lane = new_lane
                    cars[i].lc_timer = cooldown


            else:
                cars[i].lc_timer -= dt
        