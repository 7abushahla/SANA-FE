"""The bulk load of a chip, which loads connections from integer arrays straight into the mapped
chip.

A bulk load is three calls on a ``SpikingChip``. ``load_neurons(net)`` clears the chip and maps
the neurons of a network that holds no connection. ``connect_bulk(src_group, dst_group, src, dst,
weight)`` appends one connection per row to the source neuron ``src[i]`` of ``src_group``, toward
the neuron ``dst[i]`` of ``dst_group``, with the weight ``weight[i]``. An optional keyword ``delay``
gives each row a delay from 0 to 63 in Lava's meaning, as the edge attribute ``delay`` of the
integer accumulator gives it to a connection of ``chip.load``. ``finish_load()`` assigns the
synapse addresses and builds the axons. No connection object is made on the network side,
so the description of a network loaded in bulk holds no connection.

The synapse addresses and the axons follow the walk of ``chip.load``, which visits the groups in
name order, their neurons in offset order and each neuron's connections in order. A neuron's
connections are in the order of the calls, then the order of the rows within a call. A network
whose connections were made in that order by ``connect_to_neuron`` or ``connect_neurons_sparse``
and loaded by ``chip.load`` gives the same run, whatever order the calls of the bulk load come
in.
"""


def load(chip, network, connections):
    """Load ``network`` onto ``chip`` with the rows of ``connections`` and return the rows added.

    ``connections`` is an iterable of ``(src_group, dst_group, src, dst, weight)``, or of
    ``(src_group, dst_group, src, dst, weight, delay)`` for rows with delays, each passed to
    ``chip.connect_bulk`` in order, between ``chip.load_neurons(network)`` and
    ``chip.finish_load()``. A delay of None is the same as no delay.
    """
    chip.load_neurons(network)
    rows = 0
    for item in connections:
        src_group, dst_group, src, dst, weight, *rest = item
        if len(rest) > 1:
            raise ValueError(f"an item of connections holds 5 or 6 entries, not {len(item)}")
        if rest and rest[0] is not None:
            rows += chip.connect_bulk(src_group, dst_group, src, dst, weight, delay=rest[0])
        else:
            rows += chip.connect_bulk(src_group, dst_group, src, dst, weight)
    chip.finish_load()
    return rows
