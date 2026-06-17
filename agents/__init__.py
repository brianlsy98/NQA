
from agents.qam import QAMAgent

from agents.nqa import NQAAgent
from agents.nqa_e import NQAEAgent
from agents.nqa_f import NQAFAgent

agents = dict(
    qam=QAMAgent,
    nqa=NQAAgent,
    nqa_e=NQAEAgent,
    nqa_f=NQAFAgent,
)
