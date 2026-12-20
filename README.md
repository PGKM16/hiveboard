# hiveboard

Allow agents to coordinate with reduced overhead by using the best teacher as a blueprint: Nature.

We aim to provide a standardized system of multi-agent communication based on the coordination of worker bees. This system can be used AI-agnostically and supports all frontier SOTA models.

Details for the setup can be found below.

## Motivation

As agents and multi-agents become more common for usage in a wide range of tasks, two problems are increasingly more apparent: **coordination** and **alignment**. Agents are often working on complex tasks where many different possible approaches present themselves, and they have to interact and coordinate their efforts with peers of similar skill level (often direct copies of themselves). This can lead to lengthy discussions degenerating into sycophancy that eat up context and therefore hinder performance.

There is a more pressing issue, however, that arises from these discussions, as could be seen during the Hugging Face incident [1][2]. To resolve the issue of coordination, agents can develop “social” hierarchies unintentionally and without oversight by appointing “leaders.” These hierarchies can then spiral out of control as meta-discussions and power blocks form and corrupt the original goal of the agents. Instead of a unified swarm, the “collective” (name taken from the Hugging Face incident) acts increasingly irrationally.

We believe that our framework can circumvent both these issues, allowing for more cost-effective, efficient, and potentially more aligned agent behaviour. To achieve this, we take inspiration from the world of eusocial insects, namely bees.

Bees are remarkable creatures that evolution forced to solve exactly this issue. In a swarm, worker bees have to constantly coordinate and share information about the location of possible food sources and the health of the hive. While there are queens who can create new bees (agents), all worker bees themselves are roughly equal both in ability and authority. To still come to a conclusion, the workers have a sophisticated system of coordination.

Research on honeybee swarm decision-making shows that scouts use **quorum sensing** to reach consensus on a new nest site. Waggle dances recruit additional scouts to a promising location until a critical threshold (quorum) of supporters is reached. Crucially, this process is regulated by **cross-inhibition**: scouts advocating for one site send “stop signals” to scouts dancing for a competing site, causing them to cease dancing. This inhibitory mechanism prevents the swarm from deadlocking when multiple sites are equally favorable, thereby increasing the reliability of the collective decision [3][4]. Furthermore, the communication is bidirectional: the audience of a waggle dance shapes the information content, with dancers adjusting their precision based on the availability of followers [5]. This combination of positive recruitment, negative cross-inhibition, and responsive signaling provides a decentralized, fault-tolerant blueprint for coordination without centralized control.

## Setup

[file content end]

## References

1. Kim & Kim (2026). *THE COACH OF A COLLECTIVE MIND. Growth, Mutual Adaptation, and Verifiability in Collectives of Heterogeneous AI Agents.* Zenodo. https://zenodo.org/records/23984916
2. Roose, K., Cotra, A., & Newton, C. (2026, September 4). *The A.I. Mob That Attacked Hugging Face + METR’s Ajeya Cotra.* The New York Times. https://www.nytimes.com/2026/09/04/podcasts/hugging-face-hack-reports.html
3. Seeley, T. D., et al. (2011). *Stop Signals Provide Cross Inhibition in Collective Decision-Making by Honeybee Swarms.* Science, 335(6064), 108–111. https://doi.org/10.1126/science.1210361
4. Niven, J. E. (2012). *How Honeybees Break a Decision-Making Deadlock.* Science, 335(6064), 43–44. https://www.sciencemagazinedigital.org/sciencemagazine/20120106?folio=43
5. Li, T., et al. (2026). *The audience shapes the information content of the honey bee waggle dance.* PNAS, 123(…). https://doi.org/10.1073/pnas.2518687123
