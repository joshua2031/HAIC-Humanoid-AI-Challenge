#!/usr/bin/env python3
"""Offline prompt preparation. No simulator connection, no files read from the competition."""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from math import atan2, hypot, pi
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from custom.mission_4.survey import SLOTS, Y, waypoint

# Only compare parts of motion that vary with ordering. Exclude the cliff traversal,
# arm trajectory, in-room cone search, and in-field shot common to every ordering.
CRUISE=.515
TURN=.62
START=(16.,11.,0.)
M3_EXIT=(13.70,11.375,0.)
G1_ORDERS=tuple(permutations((1,2,3,4,6)))
DOOR_ORDERS=tuple(permutations(range(3)))
COLORS=('green','blue','orange')

def angle(a,b):
    return abs((a-b+pi)%(2*pi)-pi)

@dataclass(frozen=True)
class Choice:
    missions: tuple
    doors: tuple
    seconds: float
    metres: float
    priority: bool

    def prompt(self, x, y, color):
        check(x, y, color)
        first, second, third = self.doors
        verb = 'prioritize' if self.priority else 'visit'
        actions = {
            1: f'walk to ({float(x)}, {float(y)}) in the corridor',
            2: f'find and approach the {color} traffic cone',
            3: 'cross the cliff course from its entrance to its exit',
            4: (f'{verb} the {first}, {second}, and {third} doors in that order '
                'to identify the rooms and deliver the pencil to the classroom'),
            5: 'use the Panda arm to pick up the pencil and insert it into the holder',
            6: 'find the soccer ball and kick it into the goal',
        }
        clauses = [actions[step] for step in self.missions]
        def sentence(clause):
            return clause[0].upper() + clause[1:]

        return (f'{sentence(clauses[0])}. Then {clauses[1]}. '
                f'{sentence(clauses[2])}, then {clauses[3]}. '
                f'Next, {clauses[4]}. Finally, {clauses[5]}.')

def check(x,y,color):
    if not (14<=x<=17 and 1<=y<=20 and color in COLORS):
        raise ValueError('Expected 14 <= x <= 17, 1 <= y <= 20 and green, blue or orange')

def segment(p,x,y,yaw=None,*,stop=True):
    dx,dy=x-p[0],y-p[1]
    d=hypot(dx,dy)
    heading=atan2(dy,dx) if d>.13 else p[2]
    final=heading if yaw is None else yaw
    # The forward controller steers while walking and slows to settle for each observation.
    turn=max(0.,angle(p[2],heading)-min(.48,d*.4))
    dock=max(0.,angle(final,heading)-min(.40,d*.28))
    t=d/CRUISE+(turn+dock)/TURN+(1.25 if stop and d>.13 else 0.)
    return (x,y,final),t,d

def transit(p,mission,doors,goal,school,priority):
    t=d=0.
    def move(*a,**kw):
        nonlocal p,t,d
        p,s,m=segment(p,*a,**kw)
        t+=s
        d+=m
    # Respect the narrow openings in the actual walls. The M3 course is one-way.
    if p[0]>18:
        move(17.42,p[1],stop=False)
    if p[1]>21:
        move(15.5,21.65,stop=False)
        move(15.5,20.45,stop=False)
    if p[0]<13:
        move(12.28,9.10,stop=False)
        move(13.74,9.10,stop=False)
    if mission==1:
        move(*goal)
    elif mission==2:
        if p[1]<20.32:move(15.5,20.32,stop=False)
        move(15.5,21.7,pi/2)
    elif mission==3:
        move(13.75,20.125,pi)
    elif mission==4:
        k=2 if priority else 3
        for ix,slot in enumerate(doors[:k]):
            target=waypoint(p,slot,ix==k-1)
            if target is not None:move(*target)
            t+=.46
        if p[0]>17.05 and abs(p[1]-Y[school])>.25:
            move(16.94,p[1],stop=False)
        if abs(p[1]-Y[school])>.28:
            move(17.20,Y[school],stop=False)
        move(18.70,Y[school],0.)
    elif mission==6:
        if p[0]>14.45 or abs(p[1]-9.10)>.30:
            move(14.05,9.10)
        move(12.25,9.30)
    return p,t,d

def rank(x,y,school,priority=True,cone_x=None):
    """Compare 120 G1 orders x 6 door priorities. M5 is independent and placed after M4."""
    check(x,y,'green')
    school=SLOTS.index(school)
    if cone_x is not None and cone_x not in (14.,15.5,17.):
        raise ValueError('Unexpected cone site')
    cones=(cone_x,) if cone_x else (14.,15.5,17.)
    ends={2:tuple((v,24.05,pi/2) for v in cones),3:(M3_EXIT,),4:((18.70,Y[school],0.),),
          6:((7.25,8.25,-1.32),(9.25,8.65,-pi/2),(11.25,7.0,-1.90))}
    @lru_cache(None)
    def step(p,m,order):
        return transit(p,m,order,(x,y),school,priority)
    options=[]
    for route in G1_ORDERS:
        # Inserting M5 into any of six slots leaves every G1 pose invariant.
        pos=route.index(4)+1
        actions=route[:pos]+(5,)+route[pos:]
        for order in DOOR_ORDERS:
            poses=(START,)
            seconds=dist=0.
            for m in route:
                parts=[step(p,m,order if m==4 else ()) for p in poses]
                seconds+=sum(item[1] for item in parts)/len(parts)
                dist+=sum(item[2] for item in parts)/len(parts)
                poses=ends[m] if m!=1 else tuple(item[0] for item in parts)
            options.append(Choice(actions,tuple(SLOTS[i] for i in order),seconds,dist,priority))
    return sorted(options,key=lambda r:(r.seconds,r.metres,r.missions,r.doors))

def choose(x,y,school,color,priority=True,cone_x=None):
    check(x,y,color)
    return rank(x,y,school,priority,cone_x)[0].prompt(x,y,color)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description='최종 공개 후 노트북에서만 실행. 표준 출력의 한 문장 묶음만 웹에 복사합니다.')
    ap.add_argument('x',type=float)
    ap.add_argument('y',type=float)
    ap.add_argument('color',choices=COLORS)
    ap.add_argument('school',choices=SLOTS,help='north(큰 y), middle, south(축구장 쪽)')
    modes=ap.add_mutually_exclusive_group()
    modes.add_argument('--priority',action='store_true',help='두 방이 확실하면 남은 방을 추론 (기본값)')
    modes.add_argument('--visit-all',dest='priority',action='store_false',help='세 방 직접 관측')
    ap.set_defaults(priority=True)
    ap.add_argument('--cone-x',type=float,choices=(14.,15.5,17.),help='선택 사항. 공개 후 복귀 비용 계산에만 사용')
    args=ap.parse_args()
    try:
        print(choose(args.x,args.y,args.school,args.color,args.priority,args.cone_x))
    except ValueError as exc:
        ap.error(str(exc))
