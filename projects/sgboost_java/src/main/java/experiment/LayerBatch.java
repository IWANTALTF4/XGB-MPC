package experiment;

import java.io.Serializable;
import java.math.BigDecimal;
import java.math.BigInteger;
import java.util.List;
import java.util.LinkedHashMap;


public final class LayerBatch {
    private LayerBatch() {}

    public static boolean enabled() {
        String mode = Args.text("node-batching", "layer");
        if (!mode.equals("node") && !mode.equals("layer"))
            throw new IllegalArgumentException("node-batching must be node or layer");
        return mode.equals("layer");
    }

    public static final class Node implements Serializable {
        private static final long serialVersionUID = 1L;
        public final int index;
        public final String[] localGain;
        public final LinkedHashMap<String, BigDecimal[]> ownerGH;
        public final BigDecimal[] totals;
        public final BigInteger[] g, h;
        public Node(int index, String[] localGain, LinkedHashMap<String, BigDecimal[]> ownerGH,
                    BigDecimal[] totals, BigInteger[] g, BigInteger[] h) {
            this.index=index; this.localGain=localGain; this.ownerGH=ownerGH;
            this.totals=totals; this.g=g; this.h=h;
        }
    }

    public static final class Request implements Serializable {
        private static final long serialVersionUID = 1L;
        public final int tree, depth;
        public final List<Node> nodes;
        public Request(int tree, int depth, List<Node> nodes) {
            this.tree=tree; this.depth=depth; this.nodes=nodes;
        }
    }

    public static final class Result implements Serializable {
        private static final long serialVersionUID = 1L;
        public final int index;
        public final String[] gain;
        public final int[] bucket;
        public Result(int index, String[] gain, int[] bucket) {
            this.index=index; this.gain=gain; this.bucket=bucket;
        }
    }
}
