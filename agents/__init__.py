# Multi-step Methods
from agents.ifql import IFQLAgent
from agents.dsrl import DSRLAgent
from agents.qam import QAMAgent
from agents.dqc import DQCAgent

# One-step Methods
from agents.rebrac import ReBRACAgent
from agents.fql import FQLAgent
from agents.cgq import CGQAgent
from agents.fan import FANAgent

# Proposed
from agents.nqa import NQAAgent


agents = dict(
    ifql=IFQLAgent,
    dsrl=DSRLAgent,
    qam=QAMAgent,
    dqc=DQCAgent,
    rebrac=ReBRACAgent,
    fql=FQLAgent,
    cgq=CGQAgent,
    fan=FANAgent,
    nqa=NQAAgent,
)
