.. _patch_slots:

##################
 Patch Slot Edges
##################

The ``PatchSlotEdges`` method connects the points of a refined icosahedron
to the nodes of the same icosahedron one or two levels coarser (the
tokens). Every token gets a hexagonal patch of points, its own position
and one ring (one level) or two rings (two levels) around it, and every
point of the patch has a fixed slot:

-  slot 0 is the token itself,
-  slot 1 lies towards the neighbour of the token that is nearest north,
-  the slots of a ring continue counter-clockwise.

A patch has 7 slots with one ring and 19 with two. The 12 tokens with five
neighbours miss the last slot of each ring. Points on the boundary of a
patch belong to two tokens. The following example connects a data grid of
level 8 to tokens of level 6, with 19 slots:

.. code:: yaml

   edges:
     - source_name: data
       target_name: hidden
       edge_builders:
       - _target_: anemoi.graphs.edges.PatchSlotEdges
         token_resolution: 6
     - source_name: hidden
       target_name: data
       edge_builders:
       - _target_: anemoi.graphs.edges.PatchSlotEdges
         token_resolution: 6
         reverse: true

The builder also sets the edge attribute ``patch_geometry``, with the slot
and the position of the point in the patch, which the patch mappers of
``anemoi-models`` read.

.. note::

   This builder must be the only one of its edges, and both sets of nodes
   must be refined icosahedra, such as those of ``TriNodes``. Their order
   does not matter.
