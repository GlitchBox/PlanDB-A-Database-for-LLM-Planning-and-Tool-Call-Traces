"""Root package of the AgentFlow code tree.

The experiments import the inference framework under two names: test/solve.py as
`agentflow.agentflow.models...` and the framework's own modules (and test/tree_reuse/*.py) as
`agentflow.models...`. In the original setup both resolved because of two editable installs (this
root package, and agentflow/agentflow installed as the package `agentflow`, whose setuptools
finder supplied the `agentflow.<name>` submodules missing here). Adding agentflow/agentflow to this
package's search path gives the same resolution without any install, so the code runs from its
folder with PYTHONPATH=<this tree>. The original root package also held the AgentFlow training
framework (trainer, client, server, verl integration), which the experiments do not use and which
is not included.
"""

import os as _os

__version__ = "0.1.2"

__path__.append(_os.path.join(_os.path.dirname(__file__), "agentflow"))
