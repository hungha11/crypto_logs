import streamlit as st
import pandas as pd
from app.utils.data_loader import (
    load_entity_segments, load_conditional_profiles,
    load_entity_pnl, load_investor_profiles,
    load_network_metrics
)
from app.utils.charts import build_radar_chart, build_entity_ri_bar

SAMPLE_ENTITIES = [
    '1111111111111111111114oLvT2', '11165zT63eoMauKSy6yxvKULNqyNxPS3a', '111DVg88JX6vuZRsZWmkbNUHp6tcjeMTN', '111K5gj2t8nzwxzoNGYrcsiqR9XTGQq3m', '111h3ntyXqTqZJF3QkCempfRzjHdDwenN', '111rayuAUmxSh1DhQjn5fERk5qi9Tp5hd', '111vqHTKnwECQtVvtnENn99BXQAw1USXY', '111y88VwM9KuWBdEALuzfM2ccUyLGPemu', '112136QgoYJBEarPq39ctNYkerR7WNG1uV', '11215Aco4RQgvuVUMqKApH3d6mqxUQ6wZg', '1121NsMaWG7g46rEHhf4V1RFxNXucwxVtd', '1121aqsEbA6SvzfShmyUmqgg9SLQ97QoJE', '1121vkHQfqf5PEnpcr2D49ntJZX3iwToDR', '1122MYwBPNcarMM2dGpGMMCibM2CxuB8f1', '1122PnPAJYmWWMr8VCAg6cTuhNRP8KorE9', '1122UYgrDZnmjrvRv1iu8JTdbJjJ9fUxwf', '1122dSDRDerHC4N1e2uYCY3oezhhAoKuR8', '1122x3QCvjfivJC3reSjZAEXKevzxvicvi', '11234fLMj2vWu2aG17ARtyUE64y433Px35', '11238Ut8Xs25VqvDrTT9HUGsCBDZNuN6Mz', '1123Ls73CXxtNmf3zHykfgoFHzUKE6ZGe7', '1123df6DUmDMqgizbRTF9y7W25EzAcJpkf', '1123dgSvqpNp1QNFY2bn8peqF6qPKRuHGj', '1123iq5wAs11gkZH8ZZeq2pepjbSX9vyoY', '11243Yw58CGZC2T7c1hmvom7L4nGYFL7zf', '11243v94qVsfPwgFyrhfDtwed4RMNquKY3', '11244zt9vahytCsN6ctCCnXZYZYighqj86', '1124CBGHbqN6pRUHFgjymYJNMovvKoEUw6', '1124GfvSd1MVZfz4DaQR5PrYv15ATXdLha', '1124X3fMhBeBJ2CpUZ13mH1vqjpVdV2dQ7', '1124nY9AxZnc9tnR3PZMu6Yt54d5Dk3K1p', '1124wTMLMfk1h8iTKs1tAzNXxJUAC83v2b', '11252D1cinGwwbMUfuD6yvcwpz31CWXpq2', '1125A5WDf5ZdUn8EaSvqjzfdJHMM9NtKuS', '1125xRGinc6GgSJMzHreFSLPsQWxEWzAqQ', '11266bdbhH8byuCR8FbpFctNZf5EGH767w', '11267AkU2EEtUwfD6hBQNmaAdLaqvSqiMK', '1126wvfVHU166XgQsXPh26TmFaaGZ9getk', '1126zJnx8jLAosNQF46zd4gYeXtouNdoKW', '1127RmLjFDJRTAirkyheJLfgvspkWeDNCX', '1127S85raYvghML1CQCLiGnTvuX5LYZeCb', '1127gCF9kz6hr4cv7vX4JpWW85hndxDWyC', '1127jt21k52vYzyissgy1a96QAnAcyoY87', '1127m8TehXwZ6yhd6SWuqntyvexnJ3x14B', '1127yoekd2J5jh2LsddLPGcsvTAdMiYSCA', '11283opnUF37mXJ5WPL7qyqTEYYRx9isHH', '1128C3kb7ttq374BHcLcigW7hrtpnvqWzt', '1128F8gTWSaX5tJUmmHZk3PtKWLvTrESao', '1128NTF5nbSSx1Ft2stpRUwuBzEKrSYnMe', '1128NgaXVaJe6Gz3qgc4M1UEEB4qMs6djT', '1128Nivyf3UipQ39eYvsL2eJkPMDoxWxAa', '1128SC5Gg1ZoJmuUcgP4eRP5vQFj7CQ2ub', '1128T3nVnyMb5z5WiEE7iayySZKKkD41cM', '1128YV6wddmgACWZDPnSYejDoLgioNpHuA', '1128b6phWs3cd2E31Re1yFvZTF7DBpkNQG', '1128npzJrxv1L5smgvAkdKVCJFhoyWDVmW', '1128ptLEdMzvfqjDvVmeZk64auAanyRqeP', '1128vEnAhiWeqB4BmgkaUdJbKHe3Dwe2kQ', '11294n8wNCYoFm4dj4g2My2nCUyFgLZvzq', '11295RxSvmCeEecxfhjrtGXHKEjnoyPjvZ', '1129CcSPMBVpHYEGnhbE7WcBh4bDBATzbQ', '1129c6ctKKoTBWHwMwEYSi419kjhRthmiZ', '1129foftDfyGE1mb1tCM63q3xgw7tpeLXD', '1129hdEF3Ut7dBrtkYJhaKtreUfT5on7Ek', '1129y5VcxrmwBm8SwygytD5m5y7Aoqk8BP', '112A9E2bmw8ZiH2FEyLngmecS19MCQbmSD', '112AEFwKxLzVq5Q5vjrZPnhGF5B6qxaxbR', '112AVisSPqzM1ALyeiJHwxmfmFfpnguEeP', '112ApLWPN8U3Fy9tvGc4tWenKSmuHHYdSJ', '112ApsxpzAHkfgsrBHwEHxgfE5irWEi3Ey', '112Aq4kEAPvgwiBBoi9qKGkcibY6E2WaGx', '112AvMPg1SWRi8Dh9z1V1gukQMJf25FyVq', '112B1WQawMk8gp437trNVJDMTqXF6Kfe9m', '112B35ta3kdny5EXUkuocjoC28iMtcpW3T', '112BFB9ULNfP1Cw45qzf6kJNCgYNBDEBnk', '112BQ6RfEKWLdB6ivPAcz6kSnPRb7PTfm1', '112BQUf1UXNZ8L8QKXxj1Lki4oR66k8a7J', '112BT6RFuebuLd2kK3aCd1L2RzB4kNCxv9', '112BfSF6yHqgQdr1xq9YiK8CRCNZ84aCcM', '112Bp3p8yyeE72sFkXGJoUBpuxyaagoB5g', '112BqknCv6PuKTvGRC7hhUm5399r8j1vDn', '112BzmBRojPSzSJevMaVhmtrMpFjguZbc2', '112C249uyu7URLDqJNnvrJz7kzMLsZA993', '112C9UpyHxLNWP4PmbyjV6NBC5F3zcVWB4', '112CXNJCKqABq4jsGZe5AvMhJ4VNxDCHmf', '112CnP7bsjCtjmYFCyUdxynhs8FXWKtVhn', '112Cuxkn5wBRQWPfstHHmc1rggAHQWyqoL', '112D35MrqtH65wrusJhQyUqAKtspNDEtnm', '112DASZkqfciRMH4k7Jhv35bH4dodNhPbA', '112DMQgyvusJS2tfNfcBfFQ5yeaTf23Sd7', '112DSS3BRZVnpSNcJwHSTQhCZAAwH3HsbE', '112DZBVwafgFMPM3BrBh8gEhEPXt257edz', '112DcG1YJPTCb2A8brWNrYUmhzoqmdMibY', '112DfHdMi2nFZXbNZZySuwYc8E61ZQeePj', '112Dh4kRtccv4Dj38paW1NXLyYKH5eoAEE', '112DtqYVuFnsQVkcz5KuFanXVNcv8HXjdQ', '112ECpUc7Dhz96NmrvmZgx8JGtK4AF4gQ8', '112EKe1wZKM4VBnLTaX3jJYnBZaJoeBvu9', '112EL2mBZA2fZtq72Mn7R8xBEhXBRdQpBV', '112ENyx53gdQFDHbG5iLDq3rp9yHmJPNKq', '112EQio38qyy6mDs3y1VNskXMAq329wioB', '112EVh8DDgN7nciZSSXicS6oHtPgPutJDn', '112Ea5H4Us73r2sfKezSatfUghWF295fQi', '112EpAPmCZPApQq3Ho6UX9HfJwYyLhkm9L', '112FGdvv5pXJ9TCHGEAvgXecXg6H5DhVE6', '112FaNymqxEpmgVC6gCwrzXqdM4vR4jE6g', '112FaZsZCpZ3hVKkY3G5azBoFU71TDLJUc', '112FbmF1xjoeiaaviCD2VCnzRTBBmVCVc2', '112FhmuidsovM6L4EXsYGZ6XhmhQS3ZNsN', '112FmkRSAzURaHFAY5kkbmGmwaSjKvNmcu', '112FqA4ys1HLdexJ1T1HDAXdsRXpgaQ65B', '112GCd5FGVwuHSd3sF9iz1P3fgPHT4d6ci', '112GHa9G4q8YCDS3Y3o6iQYD1r4u31o7bv', '112GPvepoW6fYUTejiezUmsNeanEnoBNCD', '112GT856vG4M7JB6n37ywbBq2XTK1vCPmH', '112GTBbZ64JsP5yDTwHZzVQ4cEy3UipTRm', '112GUVwYkRPttub7CGfepQLn4fSWF23mKM', '112GhYWesmrudGMvKiV63WZakHutvsnvQH', '112Gqh2t38ywkZv6n6dGVPEQymqEmv3QBE', '112Gs9GY4CoP6UjZgp88sp3mQwpcowsq9p'
]

def render():
    st.title("🔎 Entity Lookup")
    st.markdown("Search across 1.15 million entities using an ID or address.")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        entity_id_manual = st.text_input("Entity ID (SHA-256):", help="Paste an entity ID to see its unified profile.")
    with col2:
        entity_id_sample = st.selectbox("Sample Entities:", ["-- Select --"] + SAMPLE_ENTITIES)
    
    entity_id = entity_id_manual if entity_id_manual else (entity_id_sample if entity_id_sample != "-- Select --" else None)
    
    if entity_id:
        try:
            # Load all layers
            taxonomy_df = load_entity_segments()
            profiles_df = load_investor_profiles()
            network_df = load_network_metrics()
            cond_profiles = load_conditional_profiles()
            
            # Filter
            if entity_id not in taxonomy_df['entity_id'].values:
                st.error("Entity ID not found. Try one of the representative IDs from the case studies.")
                return
            
            tax_row = taxonomy_df[taxonomy_df['entity_id'] == entity_id].iloc[0]
            prof_row = profiles_df[profiles_df['entity_id'] == entity_id].iloc[0]
            net_row = network_df[network_df['entity_id'] == entity_id].iloc[0]
            cond_row = cond_profiles[cond_profiles['entity_id'] == entity_id].iloc[0]
            
            st.divider()
            
            # Unified Card
            st.subheader(f"🆔 Entity: `{entity_id}`")
            
            col1, col2, col3 = st.columns([1, 1, 1])
            
            with col1:
                st.markdown("**Financial & Behavioral**")
                st.write(f"- **Segment:** `{tax_row['segment']}`")
                st.write(f"- **Objective:** `{prof_row['investment_objective']}`")
                st.write(f"- **Risk:** `{prof_row['risk_appetite']}`")
                st.write(f"- **PnL Status:** `{prof_row['pnl_status']}`")
                st.write(f"- **SOPR:** `{prof_row['sopr']:.4f}`")
                st.write(f"- **Received:** `{tax_row['total_received_sats']/1e8:.4f} BTC`")

            with col2:
                st.markdown("**Network Importance**")
                st.write(f"- **PageRank:** `{net_row['pagerank']:.2e}`")
                st.write(f"- **In-Degree:** `{int(net_row['in_degree_count'])}`")
                st.write(f"- **Out-Degree:** `{int(net_row['out_degree_count'])}`")
                st.write(f"- **Component Size:** `{int(net_row['component_size'])}`")
                st.plotly_chart(build_radar_chart(tax_row), use_container_width=True)

            with col3:
                st.markdown("**Regime Sensitivity**")
                st.plotly_chart(build_entity_ri_bar(cond_row), use_container_width=True)
                
            st.info(f"**Interpretation:** This entity is classified as a **{tax_row['segment']}**. "
                    f"Its network PageRank of {net_row['pagerank']:.2e} places it in the "
                    f"**{'top 1%' if net_row['pagerank'] > 1e-6 else 'peripheral'}** of the flow graph.")
            
        except Exception as e:
            st.error(f"Error loading entity data: {e}")
    else:
        st.info("Enter an Entity ID above to begin exploration. Tip: Use a Flow-Through ID to see high network centrality.")
