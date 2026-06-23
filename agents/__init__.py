
from agents.qam import QAMAgent

from agents.nqa import NQAAgent
from agents.nqa_e import NQAEAgent
from agents.nqa_f import NQAFAgent
from agents.nqa_w import NQAWAgent
from agents.nqw_a import NQWAAgent
from agents.nqw import NQWAgent

from agents.pnqa import PNQAAgent

agents = dict(
    qam=QAMAgent,
    nqa=NQAAgent,
    nqa_e=NQAEAgent,
    nqa_f=NQAFAgent,
    nqa_w=NQAWAgent,
    nqw_a=NQWAAgent,
    nqw=NQWAgent,
    pnqa=PNQAAgent
)
