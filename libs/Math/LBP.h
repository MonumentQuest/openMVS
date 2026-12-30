////////////////////////////////////////////////////////////////////
// LBA.h
//
// Copyright 2007 cDc@seacave
// Distributed under the Boost Software License, Version 1.0
// (See http://www.boost.org/LICENSE_1_0.txt)

#ifndef __SEACAVE_LBA_H__
#define __SEACAVE_LBA_H__


// I N C L U D E S /////////////////////////////////////////////////


// D E F I N E S ///////////////////////////////////////////////////

// uncomment to enable multi-threading based on OpenMP
#ifdef _USE_OPENMP
#define LBP_USE_OPENMP
#endif


namespace SEACAVE {

// S T R U C T S ///////////////////////////////////////////////////

// basic implementation of the loopy belief propagation algorithm
// based on a code originally written by Michael Waechter:
// https://github.com/nmoehrle/mvs-texturing
// Copyright(c) Michael Waechter
// Licensed under the BSD 3-Clause license
// NOTE: deliberately NOT tagged with MATH_API at class level — every method
// is defined inline in this header, so consumers can instantiate them locally.
// Tagging would force MSVC to emit __declspec(dllimport) at call sites and
// expect Math.dll to export them, but Math.dll has no out-of-line definitions.
class LBPInference
{
public:
	typedef unsigned NodeID;
	typedef unsigned LabelID;
	typedef unsigned EdgeID;
	typedef float EnergyType;

	struct DataCost {
		NodeID nodeID;
		EnergyType cost;
	};

	typedef EnergyType (STCALL *FncSmoothCost)(NodeID, NodeID, LabelID, LabelID);

protected:
	struct DirectedEdge {
		NodeID nodeID1;
		NodeID nodeID2;
		EnergyType weight;
		size_t msgs; // offset of its messages, one per label of nodeID2, in oldMsgs/newMsgs
		inline DirectedEdge(NodeID _nodeID1, NodeID _nodeID2, EnergyType _weight) : nodeID1(_nodeID1), nodeID2(_nodeID2), weight(_weight), msgs(0) {}
	};

	struct Node {
		LabelID label = 0;
		EnergyType dataCost = 0;
		std::vector<LabelID> labels;
		std::vector<EnergyType> dataCosts;
		std::vector<EdgeID> incomingEdges;
	};

	struct InEdge {
		NodeID from;
		size_t msgs;
	};
	struct OutEdge {
		NodeID to;
		EnergyType weight;
		size_t msgs;
	};

	std::vector<DirectedEdge> edges;
	std::vector<Node> nodes;
	// the messages of every directed edge in two flat buffers (one value per label of its target
	// node), allocated once the labels are final, at the first optimization
	std::vector<EnergyType> oldMsgs, newMsgs;
	// flat CSR views of nodes' labels, data costs, and incident edges built once at first Optimize()
	std::vector<size_t> nodeLabelOff, nodeInOff, nodeOutOff;
	std::vector<LabelID> allLabels;
	std::vector<EnergyType> allDataCosts;
	std::vector<InEdge> allInEdges;
	std::vector<OutEdge> allOutEdges;
	FncSmoothCost fncSmoothCost = NULL;
	// >= 0 when fncSmoothCost is the Potts model with this cost (0 for two equal labels other than
	// label 0, pottsCost otherwise): the messages then take O(labels) instead of O(labels^2)
	EnergyType pottsCost = -1;

	void BuildFlatTables() {
		const size_t nNodes = nodes.size();
		size_t numMsgs = 0;
		for (DirectedEdge& edge: edges) {
			edge.msgs = numMsgs;
			numMsgs += nodes[edge.nodeID2].labels.size();
		}
		oldMsgs.assign(numMsgs, EnergyType(0));
		newMsgs.assign(numMsgs, EnergyType(0));

		nodeLabelOff.resize(nNodes + 1);
		nodeInOff.resize(nNodes + 1);
		size_t totalLabels = 0, totalIn = 0;
		for (size_t u = 0; u < nNodes; ++u) {
			nodeLabelOff[u] = totalLabels;
			totalLabels += nodes[u].labels.size();
			nodeInOff[u] = totalIn;
			totalIn += nodes[u].incomingEdges.size();
		}
		nodeLabelOff[nNodes] = totalLabels;
		nodeInOff[nNodes] = totalIn;

		allLabels.resize(totalLabels);
		allDataCosts.resize(totalLabels);
		allInEdges.resize(totalIn);
		for (size_t u = 0; u < nNodes; ++u) {
			const Node& node = nodes[u];
			const size_t lOff = nodeLabelOff[u];
			for (size_t k = 0; k < node.labels.size(); ++k) {
				allLabels[lOff + k] = node.labels[k];
				allDataCosts[lOff + k] = node.dataCosts[k];
			}
			const size_t iOff = nodeInOff[u];
			for (size_t k = 0; k < node.incomingEdges.size(); ++k) {
				const DirectedEdge& e = edges[node.incomingEdges[k]];
				allInEdges[iOff + k] = {e.nodeID1, e.msgs};
			}
		}

		nodeOutOff.assign(nNodes + 1, 0);
		for (const DirectedEdge& e: edges)
			++nodeOutOff[e.nodeID1 + 1];
		for (size_t u = 0; u < nNodes; ++u)
			nodeOutOff[u + 1] += nodeOutOff[u];
		allOutEdges.resize(edges.size());
		std::vector<size_t> cursor(nodeOutOff.begin(), nodeOutOff.begin() + nNodes);
		for (const DirectedEdge& e: edges)
			allOutEdges[cursor[e.nodeID1]++] = {e.nodeID2, e.weight, e.msgs};
	}

public:
	LBPInference() {}
	LBPInference(NodeID nNodes) : nodes(nNodes) {}

	inline void SetNumNodes(NodeID nNodes) {
		nodes.resize(nNodes);
	}
	inline NodeID GetNumNodes() const {
		return (NodeID)nodes.size();
	}

	inline void SetNeighbors(NodeID nodeID1, NodeID nodeID2, EnergyType weight = 1) {
		nodes[nodeID2].incomingEdges.push_back((EdgeID)edges.size());
		edges.push_back(DirectedEdge(nodeID1, nodeID2, weight));
		nodes[nodeID1].incomingEdges.push_back((EdgeID)edges.size());
		edges.push_back(DirectedEdge(nodeID2, nodeID1, weight));
	}

	inline void SetDataCost(LabelID label, NodeID nodeID, EnergyType cost) {
		Node& node = nodes[nodeID];
		node.labels.push_back(label);
		const EnergyType dataCost(cost);
		node.dataCosts.push_back(dataCost);
		if (dataCost < node.dataCost) {
			node.label = label;
			node.dataCost = dataCost;
		}
		ASSERT(oldMsgs.empty()); // the labels are fixed once the optimization started
	}
	inline void SetDataCost(LabelID label, const DataCost& cost) {
		SetDataCost(label, cost.nodeID, cost.cost);
	}
	inline void SetDataCosts(LabelID label, const std::vector<DataCost>& costs) {
		for (const DataCost& cost: costs)
			SetDataCost(label, cost);
	}

	inline void SetSmoothCost(FncSmoothCost func) {
		fncSmoothCost = func;
		pottsCost = -1;
	}
	// func must be the Potts model of the given cost (see pottsCost)
	inline void SetSmoothCostPotts(FncSmoothCost func, EnergyType cost) {
		ASSERT(cost >= 0 && func(0, 0, 1, 1) == 0 && func(0, 0, 1, 2) == cost && func(0, 0, 0, 0) == cost);
		fncSmoothCost = func;
		pottsCost = cost;
	}

	EnergyType ComputeEnergy() const {
		EnergyType energy(0);
		#ifdef LBP_USE_OPENMP
		#pragma omp parallel for reduction(+:energy)
		#endif
		for (int_t nodeID = 0; nodeID < (int_t)nodes.size(); ++nodeID)
			energy += nodes[nodeID].dataCost;
		#ifdef LBP_USE_OPENMP
		#pragma omp parallel for reduction(+:energy)
		#endif
		for (int_t edgeID = 0; edgeID < (int_t)edges.size(); ++edgeID) {
			const DirectedEdge& edge = edges[edgeID];
			energy += fncSmoothCost(edge.nodeID1, edge.nodeID2, nodes[edge.nodeID1].label, nodes[edge.nodeID2].label) * edge.weight;
		}
		return energy;
	}

	void Optimize(unsigned num_iterations) {
		if (oldMsgs.empty())
			BuildFlatTables();
		const int_t nNodes((int_t)nodes.size());
		for (unsigned i = 0; i < num_iterations; ++i) {
			if (pottsCost >= 0) {
				// Potts: the energy of sending label k is the same for every receiving label but
				// k's own, which costs the smoothness less; with E0/E1 the energies of k at
				// smoothness 0/pottsCost (summed in the generic loop's order, so the messages
				// are bit-identical), the message of label j is min(E0[k=j], min_k E1[k]):
				// E0[k] <= E1[k] makes the excluded E1[k=j] irrelevant; the k of label j is
				// found in a table indexed by label (1 + k, 0 for a label node1 lacks)
				// Iterate by source node u so labelSlots and incoming edges of u are
				// built/cached once for all outgoing edges of u, and normalize each outgoing
				// message vector immediately (exact same arithmetic and order as the edge loop).
				#ifdef LBP_USE_OPENMP
				#pragma omp parallel for schedule(dynamic, 256)
				#endif
				for (int_t u = 0; u < nNodes; ++u) {
					const size_t outBegin = nodeOutOff[(size_t)u];
					const size_t outEnd = nodeOutOff[(size_t)u + 1];
					if (outBegin == outEnd)
						continue;
					const size_t l1Begin = nodeLabelOff[(size_t)u];
					const size_t nL1 = nodeLabelOff[(size_t)u + 1] - l1Begin;
					const LabelID* const labels1 = allLabels.data() + l1Begin;
					const EnergyType* const dataCosts1 = allDataCosts.data() + l1Begin;
					const size_t inBegin = nodeInOff[(size_t)u];
					const size_t inEnd = nodeInOff[(size_t)u + 1];

					thread_local std::vector<EnergyType> e0;
					thread_local std::vector<uint32_t> labelSlots;
					e0.resize(nL1);
					for (size_t k = 0; k < nL1; ++k) {
						const LabelID label1 = labels1[k];
						if (labelSlots.size() <= label1)
							labelSlots.resize(label1 + 1, 0);
						ASSERT(labelSlots[label1] == 0); // a node's labels are distinct
						labelSlots[label1] = uint32_t(k + 1);
					}

					for (size_t oeIdx = outBegin; oeIdx < outEnd; ++oeIdx) {
						const OutEdge& oe = allOutEdges[oeIdx];
						const NodeID v = oe.to;
						const EnergyType w = oe.weight;
						EnergyType minE1(std::numeric_limits<EnergyType>::max());
						for (size_t k = 0; k < nL1; ++k) {
							EnergyType energy0(dataCosts1[k] + EnergyType(0) * w);
							EnergyType energy1(dataCosts1[k] + pottsCost * w);
							for (size_t ie = inBegin; ie < inEnd; ++ie) {
								const InEdge& pre = allInEdges[ie];
								if (pre.from == v)
									continue;
								const EnergyType m = oldMsgs[pre.msgs + k];
								energy0 += m;
								energy1 += m;
							}
							e0[k] = energy0;
							if (minE1 > energy1)
								minE1 = energy1;
						}
						const size_t l2Begin = nodeLabelOff[v];
						const size_t nL2 = nodeLabelOff[v + 1] - l2Begin;
						const LabelID* const labels2 = allLabels.data() + l2Begin;
						EnergyType* const outMsgs = newMsgs.data() + oe.msgs;
						EnergyType minMsg(std::numeric_limits<EnergyType>::max());
						for (size_t j = 0; j < nL2; ++j) {
							const LabelID label2 = labels2[j];
							EnergyType minEnergy(minE1);
							if (label2 != 0 && label2 < labelSlots.size() && labelSlots[label2] != 0) {
								const EnergyType energy0(e0[labelSlots[label2] - 1]);
								if (minEnergy > energy0)
									minEnergy = energy0;
							}
							outMsgs[j] = minEnergy;
							if (minMsg > minEnergy)
								minMsg = minEnergy;
						}
						for (size_t j = 0; j < nL2; ++j)
							outMsgs[j] -= minMsg;
					}

					for (size_t k = 0; k < nL1; ++k)
						labelSlots[labels1[k]] = 0;
				}
			} else {
				#ifdef LBP_USE_OPENMP
				#pragma omp parallel for
				#endif
				for (int_t edgeID = 0; edgeID < (int_t)edges.size(); ++edgeID) {
					const DirectedEdge& edge = edges[edgeID];
					const size_t l1Begin = nodeLabelOff[edge.nodeID1];
					const size_t nL1 = nodeLabelOff[edge.nodeID1 + 1] - l1Begin;
					const size_t l2Begin = nodeLabelOff[edge.nodeID2];
					const size_t nL2 = nodeLabelOff[edge.nodeID2 + 1] - l2Begin;
					const size_t inBegin = nodeInOff[edge.nodeID1];
					const size_t inEnd = nodeInOff[edge.nodeID1 + 1];
					EnergyType* const outMsgs = newMsgs.data() + edge.msgs;
					EnergyType minMsg(std::numeric_limits<EnergyType>::max());
					for (size_t j = 0; j < nL2; ++j) {
						const LabelID label2 = allLabels[l2Begin + j];
						EnergyType minEnergy(std::numeric_limits<EnergyType>::max());
						for (size_t k = 0; k < nL1; ++k) {
							const LabelID label1 = allLabels[l1Begin + k];
							EnergyType energy(allDataCosts[l1Begin + k] + fncSmoothCost(edge.nodeID1, edge.nodeID2, label1, label2) * edge.weight);
							for (size_t ie = inBegin; ie < inEnd; ++ie) {
								const InEdge& pre = allInEdges[ie];
								if (pre.from == edge.nodeID2)
									continue;
								energy += oldMsgs[pre.msgs + k];
							}
							if (minEnergy > energy)
								minEnergy = energy;
						}
						outMsgs[j] = minEnergy;
						if (minMsg > minEnergy)
							minMsg = minEnergy;
					}
					for (size_t j = 0; j < nL2; ++j)
						outMsgs[j] -= minMsg;
				}
			}
			newMsgs.swap(oldMsgs);
		}
		#ifdef LBP_USE_OPENMP
		#pragma omp parallel for
		#endif
		for (int_t nodeID = 0; nodeID < nNodes; ++nodeID) {
			Node& node = nodes[nodeID];
			const size_t lBegin = nodeLabelOff[(size_t)nodeID];
			const size_t nL = nodeLabelOff[(size_t)nodeID + 1] - lBegin;
			const size_t inBegin = nodeInOff[(size_t)nodeID];
			const size_t inEnd = nodeInOff[(size_t)nodeID + 1];
			EnergyType minEnergy(std::numeric_limits<EnergyType>::max());
			for (size_t j = 0; j < nL; ++j) {
				EnergyType energy(allDataCosts[lBegin + j]);
				for (size_t ie = inBegin; ie < inEnd; ++ie)
					energy += oldMsgs[allInEdges[ie].msgs + j];
				if (minEnergy > energy) {
					minEnergy = energy;
					node.label = allLabels[lBegin + j];
					node.dataCost = allDataCosts[lBegin + j];
				}
			}
		}
	}

	EnergyType Optimize() {
		TD_TIMER_STARTD();
		EnergyType energy(ComputeEnergy());
		EnergyType diff(energy);
		unsigned i(0);
		#if 1
		unsigned nIncreases(0), nTotalIncreases(0);
		#endif
		while (true) {
			TD_TIMER_STARTD();
			const EnergyType last_energy(energy);
			Optimize(1);
			energy = ComputeEnergy();
			diff = last_energy - energy;
			DEBUG_ULTIMATE("\t%2u. e: %g\td: %g\tt: %s", i, last_energy, diff, TD_TIMER_GET_FMT().c_str());
			if (++i > 100 || diff == EnergyType(0))
				break;
			#if 1
			if (diff < EnergyType(0)) {
				++nTotalIncreases;
				if (++nIncreases > 3)
					break;
			} else {
				if (nTotalIncreases > 5)
					break;
				nIncreases = 0;
			}
			#else
			if (diff < EnergyType(0))
				break;
			#endif
		}
		if (diff == EnergyType(0)) {
			DEBUG_ULTIMATE("Inference converged in %u iterations: %g energy (%s)", i, energy, TD_TIMER_GET_FMT().c_str());
		} else {
			DEBUG_ULTIMATE("Inference aborted (energy increased): %u iterations, %g energy (%s)", i, energy, TD_TIMER_GET_FMT().c_str());
		}
		return energy;
	}

	inline LabelID GetLabel(NodeID nodeID) const {
		return nodes[nodeID].label;
	}
};
/*----------------------------------------------------------------*/

} // namespace SEACAVE

#endif // __SEACAVE_LBP_H__
