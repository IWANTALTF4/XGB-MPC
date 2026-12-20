package experiment;

import TreeLink.TreeLink;
import XGBoost.xgboost;
import java.io.*;
import java.nio.file.*;
import java.util.*;


public final class Export {
    private Export() {}
    private static Path path(String name){return Paths.get(System.getProperty("sgboost.output"),name);}
    private static String quoted(String text){return "\""+text.replace("\\","\\\\").replace("\"","\\\"")+"\"";}
    public static void audit(LinkedHashMap<String,int[][]> shares) throws IOException {
        if(!Experiment.enabled())return;
        try(DataOutputStream out=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(path("organizer_bucket_shares.bin"))))) {
            out.writeInt(shares.size());
            for(var entry:shares.entrySet()) {
                int[][] rows=entry.getValue();out.writeUTF(entry.getKey());out.writeInt(rows.length);
                out.writeInt(rows.length==0?Args.integer("rows",0):rows[0].length);
                for(int[] row:rows)for(int start=0;start<row.length;start+=8) {
                    int value=0;for(int j=0;j<8 && start+j<row.length;j++)value|=row[start+j]<<(7-j);
                    out.writeByte(value);
                }
            }
        }
    }
    public static void cloudOrder(Collection<String> keys) throws IOException {
        if(!Experiment.enabled())return;
        List<String> values=new ArrayList<>();for(String key:keys)values.add(quoted(key));
        Files.writeString(path("cloud_feature_order.json"),"["+String.join(",",values)+"]");
    }
    private static void node(Writer out,TreeLink node) throws IOException {
        int samples=0;for(int bit:node.data)samples+=bit;
        out.write("{\"samples\":"+samples);
        if(node.leftNode==null)out.write(",\"weight\":"+node.weight);
        else {
            out.write(",\"feature_key\":"+quoted(node.feature[0])+",\"candidate\":"+node.feature[1]+",\"gain\":"+node.feature[4]+",\"left\":");
            node(out,node.leftNode);out.write(",\"right\":");node(out,node.rightNode);
        }
        out.write("}");
    }
    public static void model(TreeLink[] trees,LinkedHashMap<String,String> names,
                             LinkedHashMap<String,double[]> cuts,xgboost model) throws IOException {
        if(!Experiment.enabled())return;
        try(Writer out=Files.newBufferedWriter(path("model.native.json"))) {
            out.write("{\"backend\":\"java_fe_she\",\"total_levels\":"+model.MaxDeep+",\"learning_rate\":"+model.LearningRate+",\"features\":{");
            boolean first=true;
            for(var entry:cuts.entrySet()) {
                if(!first)out.write(',');first=false;
                out.write(quoted(entry.getKey())+":{\"name\":"+quoted(names.get(entry.getKey()))+",\"thresholds\":");
                out.write(Arrays.toString(entry.getValue()));out.write('}');
            }
            out.write("},\"trees\":[");first=true;
            for(TreeLink tree:trees){if(!first)out.write(',');first=false;node(out,tree);}
            out.write("]}");
        }
        try(Writer out=Files.newBufferedWriter(path("predictions.native.csv"))) {
            out.write("row,label,probability\n");
            for(int i=0;i<model.testDataNums;i++)out.write(i+","+model.testDataY[i]+","+(1/(1+Math.exp(-model.testWeight[i])))+"\n");
        }
    }
}
