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


# Ablation
from agents.ablation.qam_dqc import QAMDQCAgent
from agents.ablation.qam_nqc import QAMNQCAgent
from agents.ablation.qaa_dqc import QAADQCAgent
from agents.ablation.qamf import QAMFAgent
from agents.ablation.fan_nqc import FANNQCAgent
from agents.ablation.qaa import QAAAgent

# Observation 1
from agents.observation1.qam_sde_endpoint import QAMSDEEndpointAgent
from agents.observation1.qam_sde_qgf import QAMSDEQGFAgent
from agents.observation1.qam_ode_endpoint import QAMODEEndpointAgent
from agents.observation1.qam_ode_qgf import QAMODEQGFAgent

# Observation 2
from agents.observation2.nfql import NFQLAgent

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
    qam_sde_endpoint=QAMSDEEndpointAgent,
    qam_sde_qgf=QAMSDEQGFAgent,
    qam_ode_endpoint=QAMODEEndpointAgent,
    qam_ode_qgf=QAMODEQGFAgent,
    qaa_dqc=QAADQCAgent,
    qamf=QAMFAgent,
    fan_nqc=FANNQCAgent,
    qaa=QAAAgent,
    nfql=NFQLAgent,
)
