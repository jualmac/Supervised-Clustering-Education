    # # Add preprocessor;
    # steps = [("preprocessor", preprocessor)]

    # # Add feature selection if requested;
    # if use_feature_selection:
    #     n_feat = n_features if n_features is not None else 50
    #     steps.append(("feature_selection", FeatureImportanceSelector(n_features=n_feat, mode=mode)))
    

    
    # # Add model as final step;
    # steps.append((model_name, model))
    # return Pipeline(steps)

        #     'DUMMY': create_model_pipeline(
        #     DummyModels(strategy='mean', random_state=random_state, log_mlflow=log_mlflow, **kwargs),
        #     preprocessor,
        #     model_name='DUMMY',
        #     use_feature_selection=use_feature_selection,
        #     n_features=n_features,
        #     mode=mode
        # )