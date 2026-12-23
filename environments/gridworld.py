from __future__ import annotations
from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces

class GridWorldEnv(gym.Env):
    """Fully observable grid navigation; observations contain agent/goal coordinates and obstacle map."""
    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 8}

    def __init__(self, grid_size=10, obstacle_density=0.18, max_steps=200,
                 random_map=True, ensure_path=True, randomize_start_goal=False,
                 step_reward=-1.0, goal_reward=100.0, collision_reward=-10.0,
                 timeout_reward=-20.0, render_mode=None):
        super().__init__()
        if grid_size < 4:
            raise ValueError("grid_size must be >= 4")
        if not 0 <= obstacle_density < 0.6:
            raise ValueError("obstacle_density must be in [0, 0.6)")
        self.grid_size = int(grid_size)
        self.obstacle_density = float(obstacle_density)
        self.max_steps = int(max_steps)
        self.random_map = bool(random_map)
        self.ensure_path = bool(ensure_path)
        self.randomize_start_goal = bool(randomize_start_goal)
        self.step_reward, self.goal_reward = float(step_reward), float(goal_reward)
        self.collision_reward, self.timeout_reward = float(collision_reward), float(timeout_reward)
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(4+self.grid_size**2,), dtype=np.float32)
        self.obstacles, self.agent_pos = set(), (0, 0)
        self.goal_pos, self.steps = (self.grid_size-1, self.grid_size-1), 0

    def _reachable(self, start, goal, obstacles):
        queue, seen = deque([start]), {start}
        while queue:
            x, y = queue.popleft()
            if (x, y) == goal:
                return True
            for dx, dy in ((0,-1),(0,1),(-1,0),(1,0)):
                point = (x+dx, y+dy)
                if (0 <= point[0] < self.grid_size and 0 <= point[1] < self.grid_size
                    and point not in obstacles and point not in seen):
                    seen.add(point); queue.append(point)
        return False

    def _make_map(self):
        n = self.grid_size
        for _ in range(300):
            if self.randomize_start_goal:
                cells = self.np_random.choice(n*n, size=2, replace=False)
                start = (int(cells[0] % n), int(cells[0] // n))
                goal = (int(cells[1] % n), int(cells[1] // n))
            else:
                start, goal = (0,0), (n-1,n-1)
            if not self.random_map:
                return set(), start, goal
            mask = self.np_random.random((n,n)) < self.obstacle_density
            mask[start[1],start[0]] = False
            mask[goal[1],goal[0]] = False
            obstacles = {(int(x),int(y)) for y,x in zip(*np.where(mask))}
            if not self.ensure_path or self._reachable(start,goal,obstacles):
                return obstacles,start,goal
        return set(), (0,0), (n-1,n-1)

    def _get_obs(self):
        n=self.grid_size; ax,ay=self.agent_pos; gx,gy=self.goal_pos
        grid=np.zeros((n,n),dtype=np.float32)
        for x,y in self.obstacles: grid[y,x]=1.0
        return np.concatenate((np.array([ax/(n-1),ay/(n-1),gx/(n-1),gy/(n-1)],dtype=np.float32),grid.ravel()))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options=options or {}
        if "obstacles" in options:
            self.obstacles={tuple(p) for p in options["obstacles"]}
            self.agent_pos=tuple(options.get("start",(0,0)))
            self.goal_pos=tuple(options.get("goal",(self.grid_size-1,self.grid_size-1)))
        else:
            self.obstacles,self.agent_pos,self.goal_pos=self._make_map()
        if self.agent_pos in self.obstacles or self.goal_pos in self.obstacles:
            raise ValueError("Start and goal cannot be obstacles")
        if self.agent_pos == self.goal_pos:
            raise ValueError("Start and goal must be different")
        if self.ensure_path and not self._reachable(self.agent_pos,self.goal_pos,self.obstacles):
            raise ValueError("Provided map has no path from start to goal")
        self.steps=0
        return self._get_obs(),{"agent_pos":self.agent_pos,"goal_pos":self.goal_pos}

    def step(self,action):
        if not self.action_space.contains(action): raise ValueError(f"Invalid action: {action}")
        self.steps+=1; x,y=self.agent_pos
        dx,dy={0:(0,-1),1:(0,1),2:(-1,0),3:(1,0)}[int(action)]
        nxt=(x+dx,y+dy)
        collision=(not(0<=nxt[0]<self.grid_size and 0<=nxt[1]<self.grid_size) or nxt in self.obstacles)
        reward=self.step_reward
        if collision: reward+=self.collision_reward
        else: self.agent_pos=nxt
        terminated=self.agent_pos==self.goal_pos
        if terminated: reward+=self.goal_reward
        truncated=self.steps>=self.max_steps and not terminated
        if truncated: reward+=self.timeout_reward
        info={"agent_pos":self.agent_pos,"goal_pos":self.goal_pos,"collision":bool(collision),
              "success":bool(terminated),"steps":self.steps}
        return self._get_obs(),float(reward),bool(terminated),bool(truncated),info

    def render(self):
        n=self.grid_size
        if self.render_mode=="rgb_array": return self._rgb()
        rows=[]
        for y in range(n):
            rows.append(" ".join("A" if (x,y)==self.agent_pos else "G" if (x,y)==self.goal_pos
                else "#" if (x,y) in self.obstacles else "." for x in range(n)))
        return "\n".join(rows)

    def _rgb(self,cell=32):
        n=self.grid_size
        img=np.ones((n*cell,n*cell,3),dtype=np.uint8)*245
        for x,y in self.obstacles: img[y*cell:(y+1)*cell,x*cell:(x+1)*cell]=(65,70,80)
        gx,gy=self.goal_pos; ax,ay=self.agent_pos
        img[gy*cell:(gy+1)*cell,gx*cell:(gx+1)*cell]=(70,190,110)
        img[ay*cell:(ay+1)*cell,ax*cell:(ax+1)*cell]=(65,125,230)
        for k in range(n+1):
            img[k*cell:min(k*cell+1,n*cell),:,:]=180
            img[:,k*cell:min(k*cell+1,n*cell),:]=180
        return img

    def close(self):
        pass
