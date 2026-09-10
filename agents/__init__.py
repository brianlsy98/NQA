#### Multi-step Methods
from agents.ifql import IFQLAgent
from agents.dsrl import DSRLAgent
from agents.qam import QAMAgent
from agents.dqc import DQCAgent

#### One-step Methods
from agents.rebrac import ReBRACAgent
from agents.fql import FQLAgent
from agents.cgq import CGQAgent
from agents.fan import FANAgent
######### Proposed
from agents.nqa import NQAAgent


#### Ablation
from agents.etc.qam_dqc import QAMDQCAgent
from agents.etc.qam_nqc import QAMNQCAgent
from agents.etc.qam_wo_adjoints import QAMWithoutAdjointsAgent
from agents.etc.qaa_dqc import QAADQCAgent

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
    qam_dqc=QAMDQCAgent,
    qam_nqc=QAMNQCAgent,
    qam_wo_adjoints=QAMWithoutAdjointsAgent,
    qaa_dqc=QAADQCAgent,
)
