.. _patch_slots:

##################
 Patch Slot Edges
##################

The ``PatchSlotEdges`` method connects the points of a refined icosahedron
of level 8 to the nodes of its level 6 or 7 (the tokens). Every token gets
a hexagonal patch of points, its own position and one (level 7) or two
(level 6) rings around it, and every point of the patch has a fixed slot:

-  slot 0 is the token itself,
-  slot 1 lies towards the neighbour of the token that is nearest north,
-  the slots of a ring continue counter-clockwise.

A patch has 7 slots for level 7 and 19 slots for level 6. The 12 tokens
with five neighbours miss the last slot of each ring. Points on the
boundary of a patch belong to two tokens.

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

If the source nodes are listed once per token and slot, for example the
points of a regular hexagonal template around every token,
``template_dataset`` names the Zarr store with the token (``node_index``)
and the ``patch_geometry`` of every source node. Both sets of nodes must
then be in the order of the store, and the source nodes need not form a
refined icosahedron. This is available for level 6 only.

.. note::

   This builder must be the only one of its edges. Without
   ``template_dataset``, both sets of nodes must be refined icosahedra,
   such as those of ``TriNodes``, and their order does not matter.
