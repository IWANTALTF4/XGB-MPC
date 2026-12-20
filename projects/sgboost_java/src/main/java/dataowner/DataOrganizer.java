package dataowner;

import FE.FE;
import SHE.SHE;
import TreeLink.TreeLink;
import XGBoost.xgboost;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.lang.invoke.CallSite;
import java.math.BigDecimal;
import java.math.BigInteger;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import utils.utils;
import experiment.Args;
import experiment.LayerBatch;
import java.util.ArrayList;

public class DataOrganizer {
    public int securityParam;
    public int dataNumber;
    public int binNumber = 32;
    public int paramN;
    public int DataDims;
    public int IterNums;
    public double LearningRate;
    public BigDecimal lambda;
    public int testDataNums;
    public int MaxDeep;
    public int minBinNumber;
    private int maxGH = 100;
    private FE FE;
    private xgboost XGBoost;
    private SHE SHE;
    private SHE SHE2;
    private TreeLink[] treeLinks;
    private BigInteger[] r;
    private LinkedHashMap<String, double[]> BuckteSplictInformation;
    private LinkedHashMap<String, BigInteger[]> EncBuckteSplictInformation;
    private LinkedHashMap<String, String> GlobalDataTags;
    private String[] localDataTags;
    private String organizeName = "organize";
    private double[][] rawData;
    private double[] localDataY;
    private LinkedHashMap<String, int[][]> BucketFromDOs;
    private LinkedHashMap<String, int[][]> BucketFromLocal;
    private BigInteger[] Encg;
    private BigInteger[] Ench;
    private int[] bitFromCSP;
    private String[] Globalgain = new String[5];
    private String[] localgain = new String[5];
    private double[] accuracy;
    public int thread_num = Integer.getInteger("sgboost.threads", Math.min(64, Runtime.getRuntime().availableProcessors()));
    public static int corePoolSize = 4;
    public static int maximumPoolSize = 20;
    public static int keepAliveTime = 20;
    public static TimeUnit unit = TimeUnit.MILLISECONDS;
    public static BlockingQueue<Runnable> workQueue = new LinkedBlockingQueue<Runnable>();
    public static ThreadFactory threadFactory = Thread::new;
    public static ThreadPoolExecutor threadPoolExecutor = new ThreadPoolExecutor(corePoolSize, maximumPoolSize, (long)keepAliveTime, unit, workQueue, threadFactory);

    private synchronized void sendParamsToDataOwners(ObjectOutputStream objectOutputStream, ObjectInputStream objectInputStream) throws IOException, ClassNotFoundException {
        objectOutputStream.writeObject(this.FE);
        objectOutputStream.flush();
        System.out.println("\u53d1\u9001\u52a0\u5bc6\u53c2\u6570\u5b8c\u6210");
        objectOutputStream.writeObject(this.SHE);
        objectOutputStream.flush();
        objectOutputStream.writeObject(this.r);
        objectOutputStream.flush();
        System.out.println("\u53d1\u9001\u5b89\u5168\u670d\u52a1\u5bc6\u94a5");
        LinkedHashMap<String, int[][]> Bucketdos = new LinkedHashMap<>();
        Bucketdos = (LinkedHashMap)objectInputStream.readObject();
        Bucketdos.entrySet().stream().forEach(bi -> this.BucketFromDOs.put((String)bi.getKey(), (int[][])bi.getValue()));
        System.out.println("\u63a5\u6536\u6876\u4fe1\u606f\u5b8c\u6210");
        LinkedHashMap<String, double[]> SplictInformation = new LinkedHashMap<>();
        SplictInformation = (LinkedHashMap)objectInputStream.readObject();
        SplictInformation.entrySet().stream().forEach(bi -> this.BuckteSplictInformation.put((String)bi.getKey(), (double[])bi.getValue()));
        System.out.println("\u63a5\u6536\u5206\u88c2\u4fe1\u606f\u5b8c\u6210");
        LinkedHashMap<String, String> GlobalTags = new LinkedHashMap<>();
        GlobalTags = (LinkedHashMap)objectInputStream.readObject();
        GlobalTags.entrySet().stream().forEach(bi -> this.GlobalDataTags.put((String)bi.getKey(), (String)bi.getValue()));
        System.out.println("\u63a5\u6536\u5168\u7403\u6807\u7b7e\u5b8c\u6210");
    }


    private void startServerAndDistributeParamsDataOwners(String URL2, int port) throws IOException {
        CountDownLatch countDownLatch;
        ServerSocket serverSocket = new ServerSocket();
        serverSocket.setReuseAddress(true);
        serverSocket.bind(new InetSocketAddress(URL2, port));
        System.out.println("Server:" + serverSocket.getLocalSocketAddress());
        CountDownLatch countDownLatch2 = countDownLatch = new CountDownLatch(this.paramN);
        synchronized (countDownLatch2) {
            for (int index = this.paramN; index != 0; --index) {
                threadPoolExecutor.execute(() -> {
                    try {
                        Socket socket = serverSocket.accept();
                        System.out.println("\u5efa\u7acb\u8fde\u63a5:" + socket.getInetAddress() + ":" + socket.getLocalPort());
                        ObjectOutputStream objectOutputStream = experiment.Transport.output(socket);
                        ObjectInputStream objectInputStream = experiment.Transport.input(socket);
                        this.sendParamsToDataOwners(objectOutputStream, objectInputStream);
                        utils.closeSocketServer(socket);
                    }
                    catch (IOException e) {
                        e.printStackTrace();
                    }
                    catch (ClassNotFoundException e) {
                        e.printStackTrace();
                    }
                    finally {
                        countDownLatch.countDown();
                    }
                });
            }
            try {
                countDownLatch.await();
            }
            catch (InterruptedException e) {
                e.printStackTrace();
            }
            threadPoolExecutor.shutdown();
        }
        serverSocket.close();
    }

    private void sendParamtoCSP(String URL2, int port) throws IOException, ClassNotFoundException {
        Socket socket = experiment.Transport.connect(URL2, port);
        ObjectInputStream objectInputStream = experiment.Transport.input(socket);
        ObjectOutputStream objectOutputStream = experiment.Transport.output(socket);
        System.out.println("\u5df2\u53d1\u9001\u670d\u52a1\u5668\u8fde\u63a5");
        System.out.println("\u5ba2\u6237\u7aef:" + socket.getLocalAddress() + " Port:" + socket.getLocalPort());
        System.out.println("\u670d\u52a1\u5668:" + socket.getInetAddress() + " Port:" + socket.getLocalPort());
        objectOutputStream.writeObject(this.XGBoost);
        objectOutputStream.flush();
        FE FEtoCSP = new FE();
        FEtoCSP.g = this.FE.g;
        FEtoCSP.p = this.FE.p;
        FEtoCSP.k1 = this.FE.k1;
        objectOutputStream.writeObject(FEtoCSP);
        objectOutputStream.flush();
        objectOutputStream.writeObject(this.EncBuckteSplictInformation);
        objectOutputStream.flush();
        System.out.println("\u5411CSP\u53d1\u9001\u53c2\u6570\u5b8c\u6210");
        utils.closeSocketClient(socket);
    }

    private void systemInit(int securityParam, int dataNumber, String URL2, int port, int paramN) throws ClassNotFoundException {
        this.FE = new FE();
        this.SHE = new SHE();
        this.SHE2 = new SHE();
        this.SHE.SHEInitialization(1024, 50, 200);
        this.SHE2.SHEInitialization(2560, 20, 160);
        this.r = new BigInteger[2];
        this.r[0] = this.SHE.SHEEncryption(BigInteger.ZERO);
        this.r[1] = this.SHE.SHEEncryption(BigInteger.ZERO);
        this.securityParam = securityParam;
        this.dataNumber = dataNumber;
        this.paramN = paramN;
        this.FE.FEInitialization(this.securityParam, this.dataNumber);
        this.BucketFromDOs = new LinkedHashMap();
        this.BucketFromLocal = new LinkedHashMap();
        this.BuckteSplictInformation = new LinkedHashMap();
        this.EncBuckteSplictInformation = new LinkedHashMap();
        this.GlobalDataTags = new LinkedHashMap();
        try {
            this.startServerAndDistributeParamsDataOwners(URL2, port);
        }
        catch (IOException e) {
            e.printStackTrace();
        }
        System.out.println("Organizer\u521d\u59cb\u5316\u5b8c\u6210");
    }

    private void modelinit(int DataDims, int IterNums, double LearningRate, BigDecimal lambda, int MaxDeep, int minBinNumber) {
        this.XGBoost = new xgboost();
        this.DataDims = DataDims;
        this.IterNums = IterNums;
        this.LearningRate = LearningRate;
        this.lambda = lambda;
        this.MaxDeep = MaxDeep;
        this.minBinNumber = minBinNumber;
        this.accuracy = new double[this.IterNums];
        this.XGBoost.modelInit(this.dataNumber, this.DataDims, this.IterNums, this.LearningRate, this.lambda, this.MaxDeep, this.minBinNumber);
        System.out.println("\u6a21\u578b\u521d\u59cb\u5316\u5b8c\u6210");
    }

    private void readData(String pathName) throws IOException {
        int i;
        Map<String[], double[][]> map = utils.readDataFromFile(this.dataNumber, this.DataDims, pathName);
        this.localDataTags = map.keySet().iterator().next();
        for (i = 0; i < this.localDataTags.length; ++i) {
            this.GlobalDataTags.put(this.organizeName + i, this.localDataTags[i]);
        }
        this.rawData = map.entrySet().iterator().next().getValue();
        this.localDataY = new double[this.dataNumber];
        for (i = 0; i < this.dataNumber; ++i) {
            this.localDataY[i] = this.rawData[i][this.DataDims - 1];
        }
        this.processingData();
        System.out.println("\u6570\u636e\u9884\u5904\u7406\u5b8c\u6210");
    }

    private void processingData() {
        LinkedHashMap<String, int[][]> map = new LinkedHashMap<String, int[][]>();
        double[][] rawDatasT = this.NumpyT(this.rawData);
        Integer i = 0;
        while (i < rawDatasT.length - 1) {
            List<Double> indexNumber = utils.countNumber(rawDatasT[i]);
            if (indexNumber.size() < this.binNumber) {
                double[] splictfeture = new double[indexNumber.size()];
                BigInteger[] Encsplictfeture = new BigInteger[indexNumber.size()];
                Integer j = 1;
                while (j < indexNumber.size() + 1) {
                    splictfeture[j.intValue() - 1] = indexNumber.get(j - 1);
                    Encsplictfeture[j.intValue() - 1] = this.SHE.SHEEncryption(BigInteger.ZERO.subtract(BigInteger.valueOf((long)(splictfeture[j - 1] * 100.0))));
                    Integer n = j;
                    j = j + 1;
                }
                this.BuckteSplictInformation.put(this.organizeName + i, splictfeture);
                this.EncBuckteSplictInformation.put(this.organizeName + i, Encsplictfeture);
                int[][] BinIndex = this.constructOnehotBins(rawDatasT[i], indexNumber);
                map.put(this.organizeName + i, BinIndex);
            } else {
                Integer[] index = DataOrganizer.sort(rawDatasT[i]);
                double[] splictfeture = new double[this.binNumber];
                BigInteger[] Encsplictfeture = new BigInteger[this.binNumber];
                LinkedHashMap<Integer, Integer> a = new LinkedHashMap<Integer, Integer>();
                for (int j = 0; j < index.length; ++j) {
                    a.put(index[j], j);
                }
                for (int k = 0; k < this.binNumber; ++k) {
                    splictfeture[k] = rawDatasT[i][(Integer)a.get((k + 1) * this.dataNumber / this.binNumber - 1)];
                    Encsplictfeture[k] = this.SHE.SHEEncryption(BigInteger.ZERO.subtract(BigInteger.valueOf((long)splictfeture[k] * 100L)));
                }
                this.BuckteSplictInformation.put(this.organizeName + i, splictfeture);
                this.EncBuckteSplictInformation.put(this.organizeName + i, Encsplictfeture);
                int[][] BinIndex = this.constructBins(index);
                map.put(this.organizeName + i, BinIndex);
            }
            Integer n = i;
            i = i + 1;
        }
        this.BucketFromLocal = map;
    }

    private double[][] NumpyT(double[][] Datas) {
        double[][] DatasT = new double[Datas[0].length][Datas.length];
        for (int i = 0; i < Datas[0].length; ++i) {
            for (int j = 0; j < Datas.length; ++j) {
                DatasT[i][j] = Datas[j][i];
            }
        }
        return DatasT;
    }

    public static Integer[] sort(final double[] arr) {
        Integer[] index = new Integer[arr.length];
        for (int i = 0; i < arr.length; ++i) {
            index[i] = i;
        }
        Arrays.sort(index, new Comparator<Integer>(){

            @Override
            public int compare(Integer o1, Integer o2) {
                if (arr[o1] > arr[o2]) {
                    return 1;
                }
                if (arr[o1] < arr[o2]) {
                    return -1;
                }
                return 0;
            }
        });
        Integer[] a = new Integer[index.length];
        for (int i = 0; i < index.length; ++i) {
            a[index[i].intValue()] = i;
        }
        return a;
    }

    private int[][] constructOnehotBins(double[] rawdata, List<Double> IndexNumber) {
        int[][] BinIndex = new int[IndexNumber.size() - 1][this.dataNumber];
        for (int i = 0; i < IndexNumber.size() - 1; ++i) {
            for (int j = 0; j < this.dataNumber; ++j) {
                BinIndex[i][j] = rawdata[j] < IndexNumber.get(i + 1) ? 1 : 0;
            }
        }
        return BinIndex;
    }

    private int[][] constructBins(Integer[] index) {
        int[][] BinIndex = new int[this.binNumber][this.dataNumber];
        for (int i = 0; i < this.binNumber; ++i) {
            for (int j = 0; j < this.dataNumber; ++j) {
                BinIndex[i][j] = index[j] < (i + 1) * this.dataNumber / this.binNumber ? 1 : 0;
            }
        }
        return BinIndex;
    }

    private void sendBucketGHtoCSP(ObjectOutputStream objectOutputStream, ObjectInputStream objectInputStream, int[] bit, int flag) throws IOException, ClassNotFoundException {
        objectOutputStream.writeObject(flag);
        objectOutputStream.flush();
        if (flag == 1) {
            this.localgain = this.XGBoost.caculateLocalGain(this.BucketFromLocal, bit);
            objectOutputStream.writeObject(this.localgain);
            objectOutputStream.flush();
            LinkedHashMap<String, BigDecimal[]> DataownerGH = this.XGBoost.caculateDataownerGH(this.BucketFromDOs, bit);
            objectOutputStream.writeObject(DataownerGH);
            objectOutputStream.flush();
            BigDecimal[] GH = new BigDecimal[2];
            GH = this.XGBoost.caculateGH(bit);
            objectOutputStream.writeObject(GH);
            objectOutputStream.flush();
            this.Encg = this.FE.FEEncryption(this.XGBoost.ANDoperate(this.XGBoost.ELgradient, bit));
            this.Ench = this.FE.FEEncryption(this.XGBoost.ANDoperate(this.XGBoost.ELhessian, bit));
            objectOutputStream.writeObject(this.Encg);
            objectOutputStream.flush();
            objectOutputStream.writeObject(this.Ench);
            objectOutputStream.flush();
            System.out.println("\u5411CSP\u53d1\u9001\u672c\u5730\u6700\u5927\u589e\u76ca\u3001DOsGH\u3001\u52a0\u5bc6gh\u5b8c\u6210");
        }
    }

    private void RecieveGainFromCSP(ObjectOutputStream objectOutputStream, ObjectInputStream objectInputStream) throws IOException, ClassNotFoundException {
        this.Globalgain = (String[])objectInputStream.readObject();
        this.bitFromCSP = new int[this.dataNumber];
        if (!this.Globalgain[0].equals(this.localgain[0])) {
            this.bitFromCSP = (int[])objectInputStream.readObject();
        }
        System.out.println("\u63a5\u6536\u5168\u7403\u589e\u76ca\u4e0e\u5206\u6876\u4fe1\u606f\u5b8c\u6210");
    }

    private static final class Frontier {
        final TreeLink node;
        final int index, flag;
        Frontier(TreeLink node, int index, int flag) {
            this.node=node; this.index=index; this.flag=flag;
        }
    }

    private Frontier[] applySplit(TreeLink treeNode, int depth, int[] bit, int nodeIndex) {
        int[][] localBucket;
        int len;
        int index;
        int[] leftBit = new int[this.dataNumber];
        int[] rightBit = new int[this.dataNumber];
        if (this.Globalgain[0].equals(this.localgain[0])) {
            index = Integer.valueOf(this.Globalgain[1]);
            len = this.BucketFromLocal.get(this.Globalgain[0]).length;
            localBucket = new int[len][this.dataNumber];
            localBucket = this.BucketFromLocal.get(this.Globalgain[0]);
            for (int i = 0; i < this.dataNumber; ++i) {
                leftBit[i] = bit[i] & localBucket[index][i];
                rightBit[i] = bit[i] == 1 && leftBit[i] == 0 ? 1 : 0;
            }
        } else {
            int i;
            index = Integer.valueOf(this.Globalgain[1]);
            len = this.BucketFromDOs.get(this.Globalgain[0]).length;
            localBucket = new int[len][this.dataNumber];
            localBucket = this.BucketFromDOs.get(this.Globalgain[0]);
            int[] dosBucket = new int[this.dataNumber];
            for (i = 0; i < this.XGBoost.trainDataNums; ++i) {
                for (int j = 0; j < Integer.valueOf(index) + 1; ++j) {
                    int n = i;
                    dosBucket[n] = dosBucket[n] + localBucket[j][i];
                }
            }
            for (i = 0; i < this.dataNumber; ++i) {
                int a = index + 1 - dosBucket[i] - this.bitFromCSP[i];
                leftBit[i] = bit[i] & a;
                rightBit[i] = bit[i] == 1 && leftBit[i] == 0 ? 1 : 0;
            }
        }
        treeNode.feature = this.Globalgain;
        TreeLink NodeRight = new TreeLink(rightBit, null, null);
        TreeLink NodeLeft = new TreeLink(leftBit, null, null);
        treeNode.rightNode = NodeRight;
        treeNode.leftNode = NodeLeft;
        int flagleft = 1;
        int flagright = 1;
        if (depth == this.MaxDeep || this.XGBoost.countBinNumber(leftBit) <= this.XGBoost.minBinNumber) {
            NodeLeft.weight = this.XGBoost.generateWeight(leftBit);
            flagleft = 0;
        }
        if (depth == this.MaxDeep || this.XGBoost.countBinNumber(rightBit) <= this.XGBoost.minBinNumber) {
            NodeRight.weight = this.XGBoost.generateWeight(rightBit);
            flagright = 0;
        }
        return new Frontier[]{new Frontier(NodeRight, nodeIndex*2+1, flagright),
                              new Frontier(NodeLeft, nodeIndex*2, flagleft)};
    }

    private LayerBatch.Node prepareNode(Frontier entry) {
        int[] bit=entry.node.data;
        return new LayerBatch.Node(entry.index,
            this.XGBoost.caculateLocalGain(this.BucketFromLocal, bit),
            this.XGBoost.caculateDataownerGH(this.BucketFromDOs, bit),
            this.XGBoost.caculateGH(bit),
            this.FE.FEEncryption(this.XGBoost.ANDoperate(this.XGBoost.ELgradient, bit)),
            this.FE.FEEncryption(this.XGBoost.ANDoperate(this.XGBoost.ELhessian, bit)));
    }

    private void splitLayers(TreeLink root, int tree, ObjectOutputStream output,
                             ObjectInputStream input) throws IOException, ClassNotFoundException {
        List<Frontier> frontier=new ArrayList<>();
        frontier.add(new Frontier(root, 1, 1));
        for (int depth=1; depth<this.MaxDeep && !frontier.isEmpty(); depth++) {
            List<Frontier> pending=new ArrayList<>();
            List<LayerBatch.Node> nodes=new ArrayList<>();
            for (Frontier entry:frontier) if(entry.flag==1) {
                pending.add(entry); nodes.add(prepareNode(entry));
            }
            if(nodes.isEmpty()) break;
            output.writeObject(new LayerBatch.Request(tree, depth, nodes));
            output.flush();
            Object reply=input.readObject();
            if(!(reply instanceof List)) throw new IOException("Invalid layer response");
            List<?> results=(List<?>)reply;
            if(results.size()!=pending.size()) throw new IOException("Missing layer results");
            List<Frontier> next=new ArrayList<>();
            for(int j=0;j<pending.size();j++) {
                Frontier entry=pending.get(j);
                if(!(results.get(j) instanceof LayerBatch.Result)) throw new IOException("Invalid node result");
                LayerBatch.Result result=(LayerBatch.Result)results.get(j);
                if(result.index!=entry.index) throw new IOException("Mismatched node result");
                this.localgain=nodes.get(j).localGain;
                this.Globalgain=result.gain;
                this.bitFromCSP=result.bucket;
                next.addAll(Arrays.asList(applySplit(entry.node,depth+1,entry.node.data,entry.index)));
            }
            System.out.println("BATCH tree="+tree+" depth="+depth+" nodes="+nodes.size());
            frontier=next;

            output.reset();
        }
        output.writeObject(new LayerBatch.Request(tree, 0, new ArrayList<>()));
        output.flush();
        output.reset();
    }

    private void splictNode(TreeLink treeNode, int depth, ObjectOutputStream objectOutputStream, ObjectInputStream objectInputStream, int[] bit, int flag, int TreeIndex, int nodeIndex) throws ClassNotFoundException, IOException {
        if (depth == this.MaxDeep) {
            System.out.println("\u8fbe\u5230\u6700\u5927\u6df1\u5ea6");
        } else {
            ++depth;
            this.sendBucketGHtoCSP(objectOutputStream, objectInputStream, bit, flag);
            if (flag == 0) {
                System.out.println("\u8fbe\u5230\u6700\u5c0f\u5206\u6876\u6570\u76ee\uff0c\u7ed3\u675f\u5206\u88c2");
            } else {
                this.RecieveGainFromCSP(objectOutputStream, objectInputStream);
                Frontier[] children=applySplit(treeNode,depth,bit,nodeIndex);
                TreeLink NodeRight=children[0].node, NodeLeft=children[1].node;
                int[] rightBit=NodeRight.data, leftBit=NodeLeft.data;
                int flagright=children[0].flag, flagleft=children[1].flag;
                this.splictNode(NodeRight, depth, objectOutputStream, objectInputStream, rightBit, flagright, TreeIndex, nodeIndex * 2 + 1);
                this.splictNode(NodeLeft, depth, objectOutputStream, objectInputStream, leftBit, flagleft, TreeIndex, nodeIndex * 2);
            }
        }
    }

    private TreeLink[] TrainTree(ObjectOutputStream objectOutputStream, ObjectInputStream objectInputStream) throws ClassNotFoundException, IOException {
        TreeLink[] treelink = new TreeLink[this.IterNums];
        this.XGBoost.TrueY = this.localDataY;
        experiment.Experiment.startTraining();
        for (int i = 0; i < this.IterNums; ++i) {
            System.out.println("\u7b2c" + i + "\u6b21\u8fed\u4ee3:");
            int depth = 1;
            this.XGBoost.caculategh();
            this.XGBoost.EnLargegh();
            int[] bit = new int[this.dataNumber];
            for (int j = 0; j < this.dataNumber; ++j) {
                bit[j] = 1;
            }
            int flag = 1;
            treelink[i] = new TreeLink(bit, null, null);
            if(LayerBatch.enabled()) this.splitLayers(treelink[i], i, objectOutputStream, objectInputStream);
            else this.splictNode(treelink[i], depth, objectOutputStream, objectInputStream, bit, flag, i, 1);
            this.XGBoost.sigmoid();
            experiment.Experiment.treeBoundary(i+1);
        }
        double predictionStarted=experiment.Experiment.clock();
        for(int i=0;i<this.IterNums;i++)this.Predict(treelink[i],i);
        experiment.Experiment.predictionSeconds(experiment.Experiment.clock()-predictionStarted);
        return treelink;
    }

    private void Predict(TreeLink treenode, int treeIndex) {
        for (int i = 0; i < this.XGBoost.testDataNums; ++i) {
            TreeLink TreeNode2 = new TreeLink(treenode.data, treenode.leftNode, treenode.rightNode);
            TreeNode2.feature = treenode.feature;
            TreeNode2.weight = treenode.weight;
            for (int j = 0; j < this.XGBoost.MaxDeep; ++j) {
                String[] feature = new String[5];
                feature = TreeNode2.feature;
                if (TreeNode2.rightNode != null || TreeNode2.leftNode != null) {
                    int featureIndex = Integer.valueOf(feature[1]);
                    if (featureIndex == this.BuckteSplictInformation.get(feature[0]).length) {
                        TreeNode2 = TreeNode2.rightNode;
                        continue;
                    }
                    String splictfeature = this.GlobalDataTags.get(feature[0]);
                    int index = this.XGBoost.testDataTags.get(splictfeature);
                    if (this.XGBoost.testData[i][index] < this.BuckteSplictInformation.get(feature[0])[featureIndex]) {
                        TreeNode2 = TreeNode2.leftNode;
                        continue;
                    }
                    TreeNode2 = TreeNode2.rightNode;
                    continue;
                }
                int n = i;
                this.XGBoost.testWeight[n] = this.XGBoost.testWeight[n] + TreeNode2.weight;
            }
        }
        this.XGBoost.sigmoidTestY();
        this.accuracy[treeIndex] = this.XGBoost.accuracyRate(this.XGBoost.testDataY, this.XGBoost.testDataPredictY);
        System.out.println("Accuracy: " + this.accuracy[treeIndex]);
        System.out.println("weight1:=====" + this.XGBoost.testWeight[0]);
    }

    private void startTrainTreeAndCSP(String URL2, int port) throws IOException, ClassNotFoundException {
        Socket socket = experiment.Transport.connect(URL2, port);
        ObjectInputStream objectInputStream = experiment.Transport.trainingInput(socket);
        ObjectOutputStream objectOutputStream = experiment.Transport.trainingOutput(socket);
        System.out.println("\u5df2\u53d1\u9001\u670d\u52a1\u5668\u8fde\u63a5");
        System.out.println("\u5ba2\u6237\u7aef:" + socket.getLocalAddress() + " Port:" + socket.getLocalPort());
        System.out.println("\u670d\u52a1\u5668:" + socket.getInetAddress() + " Port:" + socket.getLocalPort());
        this.treeLinks = new TreeLink[this.XGBoost.IterNums];
        objectOutputStream.writeObject(LayerBatch.enabled());
        objectOutputStream.flush();
        if(!Boolean.TRUE.equals(objectInputStream.readObject())) throw new IOException("CSP batching configuration mismatch");
        experiment.Export.audit(this.BucketFromDOs);
        this.treeLinks = this.TrainTree(objectOutputStream, objectInputStream);
        experiment.Export.model(this.treeLinks,this.GlobalDataTags,this.BuckteSplictInformation,this.XGBoost);
        String modelPath=System.getProperty("sgboost.model-output");
        if(modelPath!=null) {
            try(ObjectOutputStream model=new ObjectOutputStream(new java.io.FileOutputStream(modelPath))) {
                model.writeObject(this.treeLinks);
            }
        }
        objectOutputStream.writeObject(this.treeLinks);
        objectOutputStream.flush();
        objectOutputStream.writeObject(this.GlobalDataTags);
        objectOutputStream.flush();
        utils.closeSocketClient(socket);
    }

    private void createSocketAndSendToUserParam(String URL2, int port) throws IOException, ClassNotFoundException {
        ServerSocket serverSocket = new ServerSocket();
        serverSocket.setReuseAddress(true);
        serverSocket.bind(new InetSocketAddress(URL2, port));
        System.out.println("Server:" + serverSocket.getLocalSocketAddress());
        Socket socket = serverSocket.accept();
        System.out.println("\u8fde\u63a5\u5efa\u7acb\uff1a" + socket.getInetAddress() + ":" + socket.getLocalPort());
        ObjectOutputStream objectOutputStream = experiment.Transport.output(socket);
        ObjectInputStream objectInputStream = experiment.Transport.input(socket);
        objectOutputStream.writeObject(this.SHE2);
        objectOutputStream.flush();
        System.out.println("\u5411user\u53d1\u9001\u6a21\u578b\u53c2\u6570\u5b8c\u6210");
        objectOutputStream.writeObject(this.r);
        objectOutputStream.flush();
        System.out.println("\u53d1\u9001delta\u5b8c\u6210");
        utils.closeSocketServer(socket);
        serverSocket.close();
    }

    private void treeTraverse(TreeLink treenode) {
        if (treenode.rightNode != null || treenode.leftNode != null) {
            if (this.SHE.SHEDecryption(treenode.nowInformation).compareTo(BigInteger.ZERO) == -1) {
                treenode.leftcoffe = this.SHE2.SHEEncryption(BigInteger.ONE);
                treenode.rightcoffe = this.SHE2.SHEEncryption(BigInteger.ZERO);
            } else {
                treenode.leftcoffe = this.SHE2.SHEEncryption(BigInteger.ZERO);
                treenode.rightcoffe = this.SHE2.SHEEncryption(BigInteger.ONE);
            }
            if (treenode.rightNode != null) {
                this.treeTraverse(treenode.rightNode);
            }
            if (treenode.leftNode != null) {
                this.treeTraverse(treenode.leftNode);
            }
        }
    }

    private ConcurrentHashMap<Integer, TreeLink[]> palDncSHE(final ConcurrentHashMap<Integer, TreeLink[]> AllServerInformation) {
        final int number = AllServerInformation.size();
        final int block_size = number / (this.thread_num - 1);
        ExecutorService executorService = Executors.newFixedThreadPool(this.thread_num);
        final CountDownLatch latch = new CountDownLatch(this.thread_num);
        int i = 0;
        while (i < this.thread_num) {
            final int block_id = i++;
            executorService.execute(new Runnable(){

                @Override
                public void run() {
                    int start_id = block_id * block_size;
                    int end_id = (block_id + 1) * block_size;
                    if (block_id == DataOrganizer.this.thread_num - 1) {
                        end_id = number;
                    }
                    for (int j = start_id; j < end_id; ++j) {
                        TreeLink[] treeLink_j = (TreeLink[])AllServerInformation.get(j);
                        for (int k = 0; k < treeLink_j.length; ++k) {
                            DataOrganizer.this.treeTraverse(treeLink_j[k]);
                        }
                    }
                    latch.countDown();
                }
            });
        }
        try {
            latch.await();
        }
        catch (InterruptedException e) {
            e.printStackTrace();
        }
        executorService.shutdown();
        return AllServerInformation;
    }

    private void createSocketAndDecANDCSP(String URL2, int port) throws IOException, ClassNotFoundException {
        ServerSocket serverSocket = new ServerSocket();
        serverSocket.setReuseAddress(true);
        serverSocket.bind(new InetSocketAddress(URL2, port));
        System.out.println("Server:" + serverSocket.getLocalSocketAddress());
        Socket socket = serverSocket.accept();
        System.out.println("\u8fde\u63a5\u5efa\u7acb\uff1a" + socket.getInetAddress() + ":" + socket.getLocalPort());
        ObjectOutputStream objectOutputStream = experiment.Transport.output(socket);
        ObjectInputStream objectInputStream = experiment.Transport.input(socket);
        BigInteger[] coffe = new BigInteger[]{this.SHE.SHEEncryption(BigInteger.ONE), this.SHE.SHEEncryption(BigInteger.ZERO.subtract(BigInteger.ONE)), this.SHE2.SHEEncryption(BigInteger.ONE), this.SHE2.SHEEncryption(BigInteger.ZERO.subtract(BigInteger.ONE))};
        objectOutputStream.writeObject(coffe);
        objectOutputStream.flush();
        ConcurrentHashMap AllServerInformation = new ConcurrentHashMap();
        AllServerInformation = (ConcurrentHashMap)objectInputStream.readObject();
        ConcurrentHashMap<Object, Object> AllresposeInformation = new ConcurrentHashMap();
        AllresposeInformation = this.palDncSHE(AllServerInformation);
        objectOutputStream.writeObject(AllresposeInformation);
        objectOutputStream.flush();
        utils.closeSocketServer(socket);
        serverSocket.close();
    }

    public static void main(String[] args) throws IOException, ClassNotFoundException, InterruptedException {
        experiment.Experiment.begin();
        DataOrganizer Dataorganizer = new DataOrganizer();
        String pathName = Args.text("organizer.path", "/SGBoost/sources/Credit-4/organizeData");
        Dataorganizer.systemInit(Args.integer("fe-bits", 512), Args.integer("rows", 24000), Args.text("host", "127.0.0.1"), Args.integer("owner-param-port", 8123), Args.integer("owners", 3));
        Dataorganizer.modelinit(Args.integer("dims", 6), Args.integer("trees", 2), Args.real("learning-rate", 0.3), new BigDecimal(Args.text("lambda", "1")), Args.integer("depth", 3), Args.integer("min-leaf", 0));
        Dataorganizer.binNumber = Args.integer("bins", Dataorganizer.binNumber);
        Dataorganizer.readData(pathName);
        Thread.sleep(Args.integer("setup-sleep-ms", 0));
        Dataorganizer.sendParamtoCSP(Args.text("host", "127.0.0.1"), Args.integer("csp-param-port", 2021));
        String testpathName = Args.text("test.path", "/SGBoost/sources/Credit-4/test");
        Dataorganizer.XGBoost.readtestData(Args.integer("test-rows", 6000), Args.integer("test-dims", 18), testpathName);
        long startTime = System.currentTimeMillis();
        Thread.sleep(Args.integer("train-sleep-ms", 0));
        Dataorganizer.startTrainTreeAndCSP(Args.text("host", "127.0.0.1"), Args.integer("csp-train-port", 2023));
        for (int i = 0; i < Dataorganizer.accuracy.length; ++i) {
            System.out.print(Dataorganizer.accuracy[i] + " ");
        }
        long endTime = System.currentTimeMillis();
        System.out.println("\u7a0b\u5e8f\u8fd0\u884c\u65f6\u95f4\uff1a" + (endTime - startTime) + "ms");
        if(Boolean.getBoolean("sgboost.training-only")) {
            experiment.Experiment.releaseOwners();experiment.Experiment.finish();return;
        }
        Dataorganizer.createSocketAndSendToUserParam(Args.text("host", "127.0.0.1"), Args.integer("user-param-port", 2024));
        Dataorganizer.createSocketAndDecANDCSP(Args.text("host", "127.0.0.1"), Args.integer("decrypt-port", 8084));
    }
}
